"""
main.py - Tüm modülleri birleştiren komut satırı uygulaması.

Her karede sırasıyla:
  1. Yüzler bulanıklaştırılır (gizlilik),
  2. Kesici alet / silah benzeri nesne tespiti yapılır,
  3. Kol duruşu (poz) analizi çalıştırılır.
Herhangi bir modül risk işareti üretirse kareye "İnsan kontrolü önerilir" yazılır
ve kare Masaüstündeki "Okul Güvenlik Uyarıları" klasörüne tarih ve saatle kaydedilir
(Masaüstü bulunamazsa ornek_ciktilar/uyarilar/). Her kayıt ayrıca uyari_kaydi.csv
dosyasına bir satır olarak eklenir.

Bu sistem karar vermez, yalnızca insan kontrolüne yönlendiren risk işareti üretir.

Ortak işleme mantığı (kare_isle, AnalizOturumu) burada tanımlıdır; arayuz.py ve
degerlendirme.py de aynı fonksiyonları kullanır.

Kullanım:
    python main.py ornek.jpg
    python main.py video.mp4 --kaydet
    python main.py 0                     # webcam, ESC ile çıkış
    python main.py 0 --model dunya       # webcam + YOLO-World (silah benzeri nesneler dahil)
    python main.py video.mp4 --model modeller/best.pt --poz-kapali
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from nesne_tespiti import (GORUNTU_BOYUTU, TARAMA_ARALIGI, NesneDedektoru, NesneIzleyici, ZamansalTeyit,
                           fotograf_ayari)
from ortak import (CIKTI_KLASORU, _yazi_tipi, cikti_yolu_olustur, girdi_turu, gorsel_kaydet, kareleri_isle,
                   kaynak_fps, metin_yaz)
from pose_analizi import PozAnalizci, PozEsikleri, PozSonucu
from yuz_bulaniklastir import PARCALI_TARAMA, YuzBulaniklastirici

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
UYARI_METNI = "İnsan kontrolü önerilir"
KARAR_NOTU = "Bu sistem karar vermez, yalnızca risk işareti üretir."
UYARI_MASAUSTUNE = True                       # False: uyarılar proje içindeki ornek_ciktilar/uyarilar'a
MASAUSTU_KLASOR_ADI = "Okul Güvenlik Uyarıları"
UYARI_KAYIT_ARALIGI = 15      # Uyarı sürerken en fazla bu kadar karede bir kayıt yapılır
KAYIT_ALANLARI = ["tarih", "saat", "kaynak", "kare", "video_saniyesi", "risk_isaretleri", "dosya"]
DOSYA_ZAMAN_BICIMI = "%Y-%m-%d_%H-%M-%S"   # Windows dosya adında ':' kullanılamaz
UYARI_RENGI = (0, 0, 200)     # Koyu kırmızı (BGR)
MODUL_ADLARI = {"nesne": "nesne", "poz": "kol duruşu", "hareket": "ani kol hareketi"}


def masaustu_klasoru() -> Path | None:
    """Kullanıcının Masaüstü klasörünü bulur; bulamazsa None döndürür.

    Windows'ta Masaüstü OneDrive'a taşınmış veya adı yerelleştirilmiş ("Masaüstü") olabilir.
    Bu yüzden önce Windows'a gerçek yolu sorulur (SHGetKnownFolderPath), sonra yaygın
    yollar denenir.
    """
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class GUID(ctypes.Structure):
                _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD),
                            ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]

            # FOLDERID_Desktop = {B4BFCC3A-DB2C-424C-B029-7FE99A87C641}
            masaustu_id = GUID(0xB4BFCC3A, 0xDB2C, 0x424C,
                               (ctypes.c_ubyte * 8)(0xB0, 0x29, 0x7F, 0xE9, 0x9A, 0x87, 0xC6, 0x41))
            yol = ctypes.c_wchar_p()
            if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(masaustu_id), 0, None,
                                                          ctypes.byref(yol)) == 0:
                bulunan = Path(yol.value)
                ctypes.windll.ole32.CoTaskMemFree(yol)
                if bulunan.is_dir():
                    return bulunan
        except (OSError, AttributeError):
            pass
    ev = Path.home()
    for aday in (ev / "Desktop", ev / "Masaüstü", ev / "OneDrive" / "Desktop", ev / "OneDrive" / "Masaüstü"):
        if aday.is_dir():
            return aday
    return None


_MASAUSTU = masaustu_klasoru() if UYARI_MASAUSTUNE else None
UYARI_KLASORU = _MASAUSTU / MASAUSTU_KLASOR_ADI if _MASAUSTU else CIKTI_KLASORU / "uyarilar"
UYARI_KAYIT_DOSYASI = UYARI_KLASORU / "uyari_kaydi.csv"


# ---------------------------------------------------------------------------
# Ayarlar ve modüller
# ---------------------------------------------------------------------------
@dataclass
class AnalizAyarlari:
    """Hangi modüllerin açık olduğu ve eşik değerleri."""
    yuz: bool = True
    nesne: bool = True
    poz: bool = True
    nesne_guven: float | None = None   # None: modele göre varsayılan eşik
    model_yolu: str | None = None
    poz_esikleri: PozEsikleri = field(default_factory=PozEsikleri)
    zamansal_teyit: bool = True        # Video/webcam için; tek fotoğrafta False olmalı
    nesne_goruntu_boyutu: int = GORUNTU_BOYUTU   # Uzak nesneler için 960/1280 (yavaş)
    nesne_tarama_araligi: int = TARAMA_ARALIGI   # Canlı kamerada hız için 2-3
    yuz_parcali_tarama: bool = PARCALI_TARAMA    # Uzak yüzler için ayrıntılı tarama (yavaş)


@dataclass
class Moduller:
    """Açık olan modüllerin nesneleri (kapalı olanlar None)."""
    yuz: YuzBulaniklastirici | None = None
    nesne: NesneIzleyici | None = None
    poz: PozAnalizci | None = None

    def kapat(self) -> None:
        if self.yuz:
            self.yuz.kapat()
        if self.poz:
            self.poz.kapat()


def modulleri_olustur(ayarlar: AnalizAyarlari) -> Moduller:
    """Ayarlara göre gerekli modülleri yükler."""
    nesne = None
    if ayarlar.nesne:
        model_yolu, boyut = ayarlar.model_yolu, ayarlar.nesne_goruntu_boyutu
        if not ayarlar.zamansal_teyit:   # Tek fotoğraf: hız sorun değil, isabet öncelikli
            model_yolu, boyut = fotograf_ayari(model_yolu, boyut)
        dedektor = NesneDedektoru(model_yolu, ayarlar.nesne_guven, boyut)
        # Tek fotoğrafta zaman yoktur: teyit ve tarama aralığı kapatılır
        teyit = ZamansalTeyit() if ayarlar.zamansal_teyit else ZamansalTeyit(1, 1)
        aralik = ayarlar.nesne_tarama_araligi if ayarlar.zamansal_teyit else 1
        nesne = NesneIzleyici(dedektor, teyit, aralik)
    return Moduller(
        yuz=YuzBulaniklastirici(parcali_tarama=ayarlar.yuz_parcali_tarama) if ayarlar.yuz else None,
        nesne=nesne,
        poz=PozAnalizci(ayarlar.poz_esikleri) if ayarlar.poz else None,
    )


# ---------------------------------------------------------------------------
# Ortak kare işleme
# ---------------------------------------------------------------------------
@dataclass
class KareSonucu:
    """Bir karenin tüm modüllerden geçmiş sonucu."""
    kare: np.ndarray
    yuz_sayisi: int = 0
    nesne_tespitleri: list = field(default_factory=list)
    poz: PozSonucu | None = None
    kaynaklar: list = field(default_factory=list)   # risk işareti üreten modüller

    @property
    def uyari(self) -> bool:
        return bool(self.kaynaklar)


def uyari_yaz(kare: np.ndarray, kaynaklar: list[str]) -> np.ndarray:
    """Kareye kırmızı çerçeve ve 'İnsan kontrolü önerilir' bandı ekler."""
    yukseklik, genislik = kare.shape[:2]
    cv2.rectangle(kare, (0, 0), (genislik - 1, yukseklik - 1), UYARI_RENGI, 6)
    kaynak_metni = ", ".join(MODUL_ADLARI[k] for k in kaynaklar)
    metin = f"{UYARI_METNI} (risk işareti: {kaynak_metni})"
    boyut = 22
    while boyut > 12 and _yazi_tipi(boyut).getlength(metin) > genislik - 28:
        boyut -= 1   # Birden çok işaret varsa yazı kareye sığana kadar küçülür
    metin_yaz(kare, metin, (12, 12), boyut=boyut, arka_plan=UYARI_RENGI)
    metin_yaz(kare, KARAR_NOTU, (12, 48), boyut=14)
    return kare


def kare_isle(kare: np.ndarray, moduller: Moduller, zaman: float | None = None) -> KareSonucu:
    """Tek bir kareyi sırasıyla yüz -> nesne -> poz modüllerinden geçirir.

    zaman: saniye (video için kare_no / fps, webcam için gerçek zaman); verilmezse
    gerçek zaman kullanılır.

    Nesne ve poz analizi, yüzler bulanıklaştırılmadan önce alınan bir KOPYA üzerinde yapılır:
    yüze yakın tutulan bir nesne bulanıklık kutusunda kalıp gözden kaçmasın diye. Bu kopya
    yalnızca bellekte kullanılır; ekranda gösterilen ve diske kaydedilen kare her zaman
    yüzleri bulanık olandır. Çizimler en sonda eklenir.
    """
    if zaman is None:
        zaman = time.monotonic()
    sonuc = KareSonucu(kare=kare)
    eski_tespit = False

    # Analiz için bulanıksız kopya (yalnızca bellekte; gösterilmez, kaydedilmez)
    analiz = kare.copy() if moduller.yuz else kare

    # 1) Gizlilik: yüzleri bulanıklaştır (kare yerinde değişir)
    if moduller.yuz:
        _, sonuc.yuz_sayisi = moduller.yuz.isle(kare)

    # 2) Nesne tespiti
    if moduller.nesne:
        # Zamansal teyit + uyarı tutma: titremeler uyarıya dönüşmez, onaylanan uyarı unutulmaz
        sonuc.nesne_tespitleri, onayli, eski_tespit = moduller.nesne.guncelle(analiz, zaman)
        if onayli:
            sonuc.kaynaklar.append("nesne")

    # 3) Poz analizi
    if moduller.poz:
        sonuc.poz = moduller.poz.analiz_et(analiz, zaman)
        if sonuc.poz.risk:
            sonuc.kaynaklar.append("poz")
        if sonuc.poz.ani_hareket:
            sonuc.kaynaklar.append("hareket")

    # Çizimler
    if moduller.nesne:
        moduller.nesne.dedektor.ciz(kare, sonuc.nesne_tespitleri, teyitli="nesne" in sonuc.kaynaklar,
                                    eski=eski_tespit)
    if moduller.poz:
        moduller.poz.ciz(kare, sonuc.poz)
    if sonuc.uyari:
        uyari_yaz(kare, sonuc.kaynaklar)
    return sonuc


# ---------------------------------------------------------------------------
# Oturum: sayaçlar + uyarı karelerini kaydetme
# ---------------------------------------------------------------------------
class AnalizOturumu:
    """Bir girdinin (video, görsel, webcam) baştan sona analizini yönetir."""

    def __init__(self, ayarlar: AnalizAyarlari, kaynak_adi: str = "kare", uyari_kaydet: bool = True,
                 fps: float | None = None):
        """fps: video dosyası için kare hızı (zaman = kare_no / fps); webcam için None (gerçek zaman)."""
        self.moduller = modulleri_olustur(ayarlar)
        self.fps = fps
        self.kaynak_adi = kaynak_adi
        self.uyari_kaydet = uyari_kaydet
        self.toplam_kare = 0
        self.uyari_kare = 0
        self.nesne_kare = 0
        self.poz_kare = 0
        self.kaydedilen: list[Path] = []
        self.kayitlar: list[dict] = []     # Bu oturumda kaydedilen uyarıların tarih-saat bilgisi
        self.kayit_hatasi: str | None = None
        self._son_kayit_karesi: int | None = None
        self._onceki_uyari = False

    def isle(self, kare: np.ndarray) -> KareSonucu:
        """Kareyi işler, sayaçları günceller, gerekirse kareyi kaydeder."""
        zaman = self.toplam_kare / self.fps if self.fps else time.monotonic()
        sonuc = kare_isle(kare, self.moduller, zaman)
        self.toplam_kare += 1
        if sonuc.uyari:
            self.uyari_kare += 1
            self.nesne_kare += int("nesne" in sonuc.kaynaklar)
            # Poz sayacı iki poz kuralını da (kol duruşu, ani kol hareketi) kapsar
            self.poz_kare += int("poz" in sonuc.kaynaklar or "hareket" in sonuc.kaynaklar)
            if self.uyari_kaydet and self._kayit_zamani_mi():
                self._kaydet(sonuc)
        self._onceki_uyari = sonuc.uyari
        return sonuc

    def _kayit_zamani_mi(self) -> bool:
        """Uyarı yeni başladıysa ya da son kayıttan bu yana yeterli kare geçtiyse True."""
        return (not self._onceki_uyari or self._son_kayit_karesi is None
                or self.toplam_kare - self._son_kayit_karesi >= UYARI_KAYIT_ARALIGI)

    def _kaydet(self, sonuc: KareSonucu) -> None:
        """Kareyi tarih-saat damgasıyla kaydeder ve uyari_kaydi.csv'ye bir satır ekler."""
        simdi = datetime.now()
        ek = "_".join(sonuc.kaynaklar)
        # Aynı saniyede birden fazla kayıt olabileceği için kare numarası da ada eklenir
        yol = UYARI_KLASORU / f"{simdi:{DOSYA_ZAMAN_BICIMI}}_{self.kaynak_adi}_kare{self.toplam_kare:05d}_{ek}.jpg"
        damgali = sonuc.kare.copy()   # Ekranda gösterilen kare değişmesin
        yukseklik, genislik = damgali.shape[:2]
        metin_yaz(damgali, f"{simdi:%d.%m.%Y %H:%M:%S}", (genislik, yukseklik - 30), boyut=18)
        gorsel_kaydet(yol, damgali)

        kayit = {
            "tarih": f"{simdi:%d.%m.%Y}",
            "saat": f"{simdi:%H:%M:%S}",
            "kaynak": self.kaynak_adi,
            "kare": self.toplam_kare,
            # Video dosyasında uyarının videonun kaçıncı saniyesinde olduğu (webcam/fotoğrafta boş)
            "video_saniyesi": f"{(self.toplam_kare - 1) / self.fps:.1f}".replace(".", ",") if self.fps else "",
            "risk_isaretleri": ", ".join(MODUL_ADLARI.get(k, k) for k in sonuc.kaynaklar),
            "dosya": yol.name,
        }
        UYARI_KLASORU.mkdir(parents=True, exist_ok=True)
        yeni_dosya = not UYARI_KAYIT_DOSYASI.exists()
        try:
            # utf-8-sig ve ';' ayırıcı: Türkçe Excel dosyayı doğrudan doğru açar
            with open(UYARI_KAYIT_DOSYASI, "a", newline="", encoding="utf-8-sig" if yeni_dosya else "utf-8") as f:
                yazici = csv.DictWriter(f, fieldnames=KAYIT_ALANLARI, delimiter=";")
                if yeni_dosya:
                    yazici.writeheader()
                yazici.writerow(kayit)
        except OSError:
            # Dosya Excel'de açıkken Windows yazmaya izin vermez; görsel yine de kaydedildi
            self.kayit_hatasi = f"{UYARI_KAYIT_DOSYASI.name} yazılamadı (başka bir programda açık olabilir)."

        self.kaydedilen.append(yol)
        self.kayitlar.append(kayit)
        self._son_kayit_karesi = self.toplam_kare

    def ozet(self) -> dict:
        return {
            "toplam_kare": self.toplam_kare,
            "uyari_kare": self.uyari_kare,
            "nesne_kare": self.nesne_kare,
            "poz_kare": self.poz_kare,
            "kaydedilen": len(self.kaydedilen),
            "kayit_hatasi": self.kayit_hatasi,
        }

    def kapat(self) -> None:
        self.moduller.kapat()


def kayitlari_oku() -> list[dict]:
    """uyari_kaydi.csv'deki kayıtları en yeniden eskiye döndürür (görseli silinmiş olanlar hariç)."""
    if not UYARI_KAYIT_DOSYASI.exists():
        return []
    with open(UYARI_KAYIT_DOSYASI, newline="", encoding="utf-8-sig") as f:
        kayitlar = list(csv.DictReader(f, delimiter=";"))
    return [k for k in reversed(kayitlar) if (UYARI_KLASORU / k.get("dosya", "")).is_file()]


def ozet_yazdir(ozet: dict) -> None:
    print("\n========== ÖZET ==========")
    print(f"Toplam kare                 : {ozet['toplam_kare']}")
    print(f"Uyarı verilen kare          : {ozet['uyari_kare']}")
    print(f"  - nesne modülünden        : {ozet['nesne_kare']}")
    print(f"  - poz modülünden          : {ozet['poz_kare']}  (kol duruşu / ani kol hareketi)")
    print(f"Kaydedilen uyarı karesi     : {ozet['kaydedilen']}  ({UYARI_KLASORU})")
    if ozet["kaydedilen"]:
        print(f"Tarih-saat kaydı            : {UYARI_KAYIT_DOSYASI}")
    print(KARAR_NOTU)


# ---------------------------------------------------------------------------
# Komut satırı
# ---------------------------------------------------------------------------
def arguman_ayristir() -> argparse.Namespace:
    a = argparse.ArgumentParser(description="Okul girişi güvenlik analizi (prototip). " + KARAR_NOTU)
    a.add_argument("girdi", help="Görsel yolu, video yolu veya webcam için 0")
    a.add_argument("--model", default=None,
                   help="'dunya' (YOLO-World, silah benzeri nesneler dahil; fotoğrafta otomatik olarak büyük "
                        "model), 'dunya-buyuk' ya da eğitilmiş YOLO modeli yolu (varsayılan: COCO yolov8n.pt)")
    a.add_argument("--guven", type=float, default=None, help="Nesne tespiti güven eşiği (varsayılan: modele göre)")
    a.add_argument("--boyut", type=int, default=GORUNTU_BOYUTU,
                   help="YOLO girdi boyutu; uzak nesneler için 960 veya 1280 (yavaş)")
    a.add_argument("--tarama-araligi", type=int, default=None,
                   help="Nesne tespiti her N karede bir (varsayılan: webcam 2, diğerleri 1)")
    a.add_argument("--yuz-kapali", action="store_true", help="Yüz bulanıklaştırmayı kapat")
    a.add_argument("--nesne-kapali", action="store_true", help="Nesne tespitini kapat")
    a.add_argument("--poz-kapali", action="store_true", help="Poz analizini kapat")
    a.add_argument("--kaydet", action="store_true", help="İşlenmiş çıktıyı ornek_ciktilar/ içine kaydet")
    a.add_argument("--gosterme", action="store_true", help="Pencere açma (sunucu/test için)")
    return a.parse_args()


def main() -> None:
    args = arguman_ayristir()
    ayarlar = AnalizAyarlari(
        yuz=not args.yuz_kapali,
        nesne=not args.nesne_kapali,
        poz=not args.poz_kapali,
        nesne_guven=args.guven,
        zamansal_teyit=girdi_turu(args.girdi) != "gorsel",
        model_yolu=args.model,
        nesne_goruntu_boyutu=args.boyut,
        nesne_tarama_araligi=args.tarama_araligi or (2 if girdi_turu(args.girdi) == "webcam" else 1),
    )
    kaynak_adi = "webcam" if girdi_turu(args.girdi) == "webcam" else Path(args.girdi).stem
    oturum = AnalizOturumu(ayarlar, kaynak_adi, fps=kaynak_fps(args.girdi))
    cikti = cikti_yolu_olustur(args.girdi, "analiz") if args.kaydet else None
    try:
        kareleri_isle(args.girdi, lambda kare: oturum.isle(kare).kare, cikti, goster=not args.gosterme)
    finally:
        oturum.kapat()
    ozet_yazdir(oturum.ozet())
    if cikti:
        print(f"İşlenmiş çıktı: {cikti}")


if __name__ == "__main__":
    main()
