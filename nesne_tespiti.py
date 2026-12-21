"""
nesne_tespiti.py - YOLOv8 ile kesici alet / silah benzeri nesne tespiti.

Varsayılan olarak COCO veri setinde ön eğitimli `yolov8n.pt` modeli kullanılır ve
yalnızca `knife` (bıçak) ve `scissors` (makas) sınıfları dikkate alınır.
COCO'da silah sınıfı olmadığı için iki seçenek daha vardır:
  * `--model dunya`: YOLO-World (açık sözcük dağarcıklı YOLOv8). Eğitim gerektirmeden
    "gun", "pistol", "toy gun" gibi metin komutlarıyla tespit yapar.
  * `--model modeller/best.pt`: Colab'da ince ayar yapılmış model (bkz. egitim_colab.md).

Video ve webcam'de:
  * Zamansal teyit: son TEYIT_PENCERE taramanın en az TEYIT_EN_AZ tanesinde tespit varsa
    risk işareti onaylanır (tek karelik titremeler uyarıya dönüşmez).
  * Uyarı tutma: onaylanan risk işareti, nesne bir an görünmez olsa bile UYARI_TUTMA_SANIYE
    boyunca sürer ve son görülen kutu ekranda kalır.
  * Tarama aralığı: ağır YOLO modeli istenirse her N karede bir çalıştırılır (canlı kamerada hız).

Tespit bir karar değildir; yalnızca insan kontrolüne yönlendiren bir risk işaretidir.

Tek başına kullanım:
    python nesne_tespiti.py ornek.jpg
    python nesne_tespiti.py video.mp4 --kaydet --guven 0.3
    python nesne_tespiti.py 0 --model dunya          # webcam + YOLO-World
    python nesne_tespiti.py 0 --model modeller/best.pt
"""

from __future__ import annotations

import argparse
import hashlib
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from ortak import MODEL_KLASORU, cikti_yolu_olustur, girdi_turu, kaynak_fps, kareleri_isle, metin_yaz

# ---------------------------------------------------------------------------
# Eşik değerleri ve ayarlar
# ---------------------------------------------------------------------------
NESNE_GUVEN_ESIGI = 0.35            # COCO / ince ayarlı model için güven eşiği
DUNYA_GUVEN_ESIGI = 0.15            # YOLO-World skorları doğası gereği daha düşüktür
VARSAYILAN_MODEL = "yolov8n.pt"     # COCO ön eğitimli, ilk kullanımda indirilir
GORUNTU_BOYUTU = 640                # YOLO girdi boyutu; uzak/küçük nesneler için 960 veya 1280 (yavaş)
TEYIT_PENCERE = 5                   # Zamansal teyitte bakılan son tarama sayısı
TEYIT_EN_AZ = 3                     # Bu pencerede en az kaç taramada tespit olmalı
ADAY_EN_DUSUK_GUVEN = 0.02         # Tanılama: eşiğin altındaki adaylar bu skordan itibaren listelenir
UYARI_TUTMA_SANIYE = 3.0            # Onaylanan uyarı, son tespitten sonra bu kadar sürer
TARAMA_ARALIGI = 1                  # Nesne tespiti her N karede bir (1 = her kare)

# YOLO-World (eğitimsiz, metin komutlu tespit) ayarları
DUNYA_ANAHTARI = "dunya"            # --model dunya ile seçilir
DUNYA_TEMEL_MODEL = "yolov8s-worldv2.pt"
# Büyük YOLO-World: eğitimsiz aramada belirgin biçimde daha isabetli ama ~5 kat yavaş
# (CPU'da fotoğraf başına ~6 sn). Canlı kamera için uygun değil, tek fotoğraf için uygun.
DUNYA_BUYUK_ANAHTARI = "dunya-buyuk"
DUNYA_BUYUK_TEMEL_MODEL = "yolov8x-worldv2.pt"
FOTOGRAF_GORUNTU_BOYUTU = 1280      # Tek fotoğrafta hız sorun değil: küçük nesneler için yüksek çözünürlük
FOTOGRAFTA_BUYUK_DUNYA = True       # YOLO-World seçiliyse fotoğrafta büyük (daha isabetli) model
# Aynı nesneyi farklı sözcüklerle tarif etmek YOLO-World'ün eşleşme şansını artırır.
# Oyuncak/plastik tarifleri, test nesneleri oyuncak olduğu için özellikle eklenmiştir.
DUNYA_SINIFLARI = [
    "gun", "pistol", "handgun", "toy gun", "toy pistol", "plastic toy gun",
    "knife", "kitchen knife", "toy knife", "scissors",
]

# Ek model: YOLO-World test için kullanılan oyuncak tabancayı tanımadığından, o oyuncağın kendi
# çekimlerimizle eğitilmiş küçük bir YOLOv8n modeli YOLO-World ile birlikte çalışır. Dosya yoksa
# atlanır ve yalnızca YOLO-World kullanılır.
EK_MODEL_DOSYASI = "oyuncak_silah.pt"   # modeller/ içinde
EK_MODEL_GUVEN_ESIGI = 0.40
EK_MODEL_GORUNTU_BOYUTU = 640
EK_MODEL_CAKISMA_ESIGI = 0.4         # Aynı nesneye iki kutu çizilmesin

# Sınıf adı bu anahtar sözcüklerden birini içeriyorsa hedef sayılır ve Türkçe etiket alır.
# Sıra önemlidir (ilk eşleşen kullanılır). Böylece "handgun", "toy_gun", "kitchen knife"
# gibi ince ayarlı modellerdeki adlar da kendiliğinden tanınır. COCO'da yalnızca
# knife/scissors eşleşir.
HEDEF_ANAHTARLARI = {
    "scissors": "makas",
    "knife": "kesici alet",
    "blade": "kesici alet",
    "gun": "silah benzeri nesne",
    "pistol": "silah benzeri nesne",
    "revolver": "silah benzeri nesne",
    "rifle": "silah benzeri nesne",
    "weapon": "silah benzeri nesne",
    "silah": "silah benzeri nesne",     # Ek model (oyuncak_silah)
    "riskli": "riskli nesne",           # Tek sınıflı ince ayar (riskli_nesne)
}

KUTU_RENGI = (0, 165, 255)          # Turuncu (BGR): teyit edilmiş tespit
BEKLEYEN_KUTU_RENGI = (0, 220, 255) # Sarı: henüz teyit edilmemiş tespit
KUTU_KALINLIGI = 2


def fotograf_ayari(model_yolu: str | None, goruntu_boyutu: int) -> tuple[str | None, int]:
    """Tek fotoğraf için model ve girdi boyutunu isabet öncelikli seçer.

    Fotoğrafta hız sorun olmadığından çözünürlük en az FOTOGRAF_GORUNTU_BOYUTU yapılır ve
    YOLO-World seçiliyse büyük model kullanılır. Bir denemede aynı fotoğraftaki tabanca küçük
    modelde 640'ta %3, büyük modelde 640'ta %7, 1280'de %51 skor aldı.
    """
    if FOTOGRAFTA_BUYUK_DUNYA and model_yolu == DUNYA_ANAHTARI:
        model_yolu = DUNYA_BUYUK_ANAHTARI
    return model_yolu, max(goruntu_boyutu, FOTOGRAF_GORUNTU_BOYUTU)


def turkce_etiket(sinif: str) -> str | None:
    """Sınıf adı bir hedef anahtar sözcük içeriyorsa Türkçe etiketini, değilse None döndürür."""
    ad = sinif.lower().replace("_", " ").replace("-", " ")
    for anahtar, etiket in HEDEF_ANAHTARLARI.items():
        if anahtar in ad:
            return etiket
    return None


class ZamansalTeyit:
    """Son `pencere` taramanın en az `en_az` tanesinde tespit varsa risk işaretini onaylar.

    Tek bir fotoğraf için pencere=1, en_az=1 verilir (teyit kapalı).
    """

    def __init__(self, pencere: int = TEYIT_PENCERE, en_az: int = TEYIT_EN_AZ):
        self.en_az = min(en_az, pencere)
        self.gecmis: deque[bool] = deque(maxlen=pencere)

    def guncelle(self, tespit_var: bool) -> bool:
        self.gecmis.append(bool(tespit_var))
        return bool(tespit_var) and sum(self.gecmis) >= self.en_az


class NesneIzleyici:
    """Dedektörü zaman içinde yönetir: tarama aralığı, zamansal teyit ve uyarı tutma.

    guncelle() her karede çağrılır ve (çizilecek tespitler, risk onaylı mı, tespitler eski mi)
    döndürür. `zaman` saniye cinsindendir (video için kare_no / fps, webcam için gerçek zaman).
    """

    def __init__(self, dedektor: "NesneDedektoru", teyit: ZamansalTeyit | None = None,
                 tarama_araligi: int = TARAMA_ARALIGI, tutma_saniye: float = UYARI_TUTMA_SANIYE):
        self.dedektor = dedektor
        self.teyit = teyit or ZamansalTeyit()
        self.tarama_araligi = max(1, tarama_araligi)
        self.tutma_saniye = tutma_saniye
        self._kare_no = 0
        self._son_tespitler: list[dict] = []
        self._son_tespit_zamani: float | None = None
        self._son_onay_zamani: float | None = None

    def guncelle(self, kare: np.ndarray, zaman: float) -> tuple[list[dict], bool, bool]:
        tarandi = self._kare_no % self.tarama_araligi == 0
        self._kare_no += 1
        taze: list[dict] = []
        if tarandi:
            taze = self.dedektor.tespit_et(kare)
            if self.teyit.guncelle(bool(taze)):
                self._son_onay_zamani = zaman
            if taze:
                self._son_tespitler, self._son_tespit_zamani = taze, zaman

        # Onaylanan uyarı, son onaydan sonra tutma süresi boyunca aktif kalır
        onayli = self._son_onay_zamani is not None and zaman - self._son_onay_zamani <= self.tutma_saniye
        if taze:
            return taze, onayli, False

        # Bu karede tespit yoksa son kutular gösterilir: uyarı sürüyorsa tutma süresince,
        # uyarı yoksa yalnızca tarama atlanan karelerde (kutu yanıp sönmesin diye)
        yakin = self._son_tespit_zamani is not None and zaman - self._son_tespit_zamani <= self.tutma_saniye
        if yakin and (onayli or not tarandi):
            return self._son_tespitler, onayli, True
        return [], onayli, False


class NesneDedektoru:
    """YOLOv8 modeliyle hedef sınıflardaki nesneleri bulan sınıf."""

    def __init__(self, model_yolu: str | None = None, guven_esigi: float | None = None,
                 goruntu_boyutu: int = GORUNTU_BOYUTU):
        from ultralytics import YOLO  # Ağır kütüphane; yalnızca gerektiğinde yüklenir

        dunya = model_yolu in (DUNYA_ANAHTARI, DUNYA_BUYUK_ANAHTARI)
        if guven_esigi is None:
            guven_esigi = DUNYA_GUVEN_ESIGI if dunya else NESNE_GUVEN_ESIGI
        self.guven_esigi = guven_esigi
        self.goruntu_boyutu = goruntu_boyutu
        if dunya:
            temel = DUNYA_BUYUK_TEMEL_MODEL if model_yolu == DUNYA_BUYUK_ANAHTARI else DUNYA_TEMEL_MODEL
            self.model = YOLO(self._dunya_modeli_hazirla(temel))
        else:
            self.model = YOLO(self._model_yolunu_coz(model_yolu))

        ek_yol = MODEL_KLASORU / EK_MODEL_DOSYASI
        self.ek_model = YOLO(str(ek_yol)) if dunya and ek_yol.exists() else None

        # Modelin sınıf listesinden hedef sınıfların numaralarını bul
        self.sinif_adlari = {int(i): str(ad) for i, ad in self.model.names.items()}
        self.hedef_idler = [i for i, ad in self.sinif_adlari.items() if turkce_etiket(ad)]
        if not self.hedef_idler:
            # Özel eğitilmiş modelde bilinen ad yoksa modelin tüm sınıfları kullanılır
            print("[bilgi] Modelde bilinen hedef sınıf adı yok; modelin tüm sınıfları kullanılacak.")
            self.hedef_idler = list(self.sinif_adlari)

    @staticmethod
    def _dunya_modeli_hazirla(temel_model: str = DUNYA_TEMEL_MODEL) -> str:
        """YOLO-World modelini DUNYA_SINIFLARI ile hazırlayıp sınıfları gömülü olarak kaydeder.

        Metin komutlarını işlemek için CLIP gerekir (ilk seferde Ultralytics kendisi kurar ve
        CLIP ağırlıklarını indirir; birkaç dakika sürebilir). Sonuç kaydedildiği için sonraki
        açılışlarda CLIP'e gerek kalmaz. Sınıf listesi değişirse dosya adı da değişir.
        """
        imza = hashlib.md5(",".join(DUNYA_SINIFLARI).encode()).hexdigest()[:8]
        gomulu = MODEL_KLASORU / f"{Path(temel_model).stem}_{imza}.pt"
        if not gomulu.exists():
            from ultralytics import YOLOWorld

            print("[bilgi] YOLO-World ilk kez hazırlanıyor (CLIP indirilebilir, birkaç dakika sürebilir)...")
            MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
            model = YOLOWorld(str(MODEL_KLASORU / temel_model))
            model.set_classes(DUNYA_SINIFLARI)
            model.save(str(gomulu))
        return str(gomulu)

    @staticmethod
    def _model_yolunu_coz(model_yolu: str | None) -> str:
        """Varsayılan model modeller/ klasörüne indirilir; diğer yollar olduğu gibi kullanılır."""
        if model_yolu is None or model_yolu == VARSAYILAN_MODEL:
            MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
            return str(MODEL_KLASORU / VARSAYILAN_MODEL)
        if not Path(model_yolu).exists():
            raise FileNotFoundError(f"Model bulunamadı: {model_yolu}")
        return model_yolu

    def tespit_et(self, kare: np.ndarray, guven_esigi: float | None = None) -> list[dict]:
        """Karedeki hedef nesneleri döndürür: [{'sinif', 'etiket', 'guven', 'kutu'}].

        guven_esigi verilirse modelin eşiği yerine o kullanılır (tanılama için).
        """
        sonuc = self.model.predict(
            kare,
            conf=self.guven_esigi if guven_esigi is None else guven_esigi,
            classes=self.hedef_idler,
            imgsz=self.goruntu_boyutu,
            verbose=False,
        )[0]

        tespitler = []
        for kutu in sonuc.boxes:
            sinif_id = int(kutu.cls[0])
            sinif = self.sinif_adlari[sinif_id]
            x1, y1, x2, y2 = (int(v) for v in kutu.xyxy[0].tolist())
            tespitler.append({
                "sinif": sinif,
                "etiket": turkce_etiket(sinif) or sinif,
                "guven": float(kutu.conf[0]),
                "kutu": (x1, y1, x2, y2),
            })
        if self.ek_model is not None:
            tespitler += self._ek_model_tespitleri(kare, guven_esigi)
        return tespitler

    def _ek_model_tespitleri(self, kare: np.ndarray, guven_esigi: float | None) -> list[dict]:
        """Kendi oyuncağımızla eğitilen ek modelin tespitleri (tespit_et ile aynı biçimde)."""
        sonuc = self.ek_model.predict(kare, conf=EK_MODEL_GUVEN_ESIGI if guven_esigi is None else guven_esigi,
                                      imgsz=EK_MODEL_GORUNTU_BOYUTU, iou=EK_MODEL_CAKISMA_ESIGI, verbose=False)[0]
        return [{
            "sinif": sonuc.names[int(kutu.cls[0])],
            "etiket": turkce_etiket(sonuc.names[int(kutu.cls[0])]) or sonuc.names[int(kutu.cls[0])],
            "guven": float(kutu.conf[0]),
            "kutu": tuple(int(v) for v in kutu.xyxy[0].tolist()),
        } for kutu in sonuc.boxes]

    def adaylar(self, kare: np.ndarray, en_fazla: int = 5) -> list[dict]:
        """Eşiğin altında kalanlar dahil en olası hedef nesneleri skor sırasıyla döndürür.

        Bir fotoğrafta risk işareti çıkmadığında modelin nesneyi hiç görmediğini mi, yoksa
        düşük skorla mı gördüğünü anlamak için kullanılır.
        """
        tespitler = self.tespit_et(kare, guven_esigi=ADAY_EN_DUSUK_GUVEN)
        return sorted(tespitler, key=lambda t: t["guven"], reverse=True)[:en_fazla]

    @staticmethod
    def ciz(kare: np.ndarray, tespitler: list[dict], teyitli: bool = True, eski: bool = False) -> np.ndarray:
        """Tespitlerin etrafına kutu ve güven skoru çizer.

        Henüz teyit edilmemiş tespitler sarı kutu ve "doğrulanıyor" notuyla, bu karede
        görülmeyip az önce görülenler "son görülme" notuyla gösterilir.
        """
        renk = KUTU_RENGI if teyitli else BEKLEYEN_KUTU_RENGI
        not_metni = " (son görülme)" if eski else ("" if teyitli else " (doğrulanıyor)")
        for t in tespitler:
            x1, y1, x2, y2 = t["kutu"]
            cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 1 if eski else KUTU_KALINLIGI)
            metin = f"{t['etiket']} %{t['guven'] * 100:.0f}" + not_metni
            metin_yaz(kare, metin, (x1, max(0, y1 - 24)), renk=(0, 0, 0), boyut=16, arka_plan=renk)
        return kare

    def isle(self, kare: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """Kareyi işler (teyitsiz); (çizimli kare, tespit listesi) döndürür."""
        tespitler = self.tespit_et(kare)
        return self.ciz(kare, tespitler), tespitler


# ---------------------------------------------------------------------------
# Komut satırı
# ---------------------------------------------------------------------------
def arguman_ayristir() -> argparse.Namespace:
    ayristirici = argparse.ArgumentParser(description="YOLOv8 ile kesici alet / silah benzeri nesne tespiti.")
    ayristirici.add_argument("girdi", help="Görsel yolu, video yolu veya webcam için 0")
    ayristirici.add_argument("--model", default=None,
                             help="'dunya' (YOLO-World), 'dunya-buyuk' (büyük YOLO-World, fotoğraf için; yavaş) "
                                  "ya da eğitilmiş model yolu (varsayılan: COCO yolov8n.pt)")
    ayristirici.add_argument("--guven", type=float, default=None,
                             help=f"Güven eşiği (varsayılan: COCO {NESNE_GUVEN_ESIGI}, YOLO-World {DUNYA_GUVEN_ESIGI})")
    ayristirici.add_argument("--boyut", type=int, default=GORUNTU_BOYUTU,
                             help="YOLO girdi boyutu (uzak nesneler için 960 veya 1280; daha yavaş)")
    ayristirici.add_argument("--kaydet", action="store_true", help="Çıktıyı ornek_ciktilar/ içine kaydet")
    ayristirici.add_argument("--gosterme", action="store_true", help="Pencere açma (sunucu/test için)")
    return ayristirici.parse_args()


def main() -> None:
    args = arguman_ayristir()
    model_yolu, boyut = args.model, args.boyut
    if girdi_turu(args.girdi) == "gorsel":
        model_yolu, boyut = fotograf_ayari(model_yolu, boyut)
    dedektor = NesneDedektoru(model_yolu, args.guven, boyut)
    # Tek fotoğrafta zaman bilgisi yoktur; teyit yalnızca video/webcam'de uygulanır
    teyit = ZamansalTeyit(1, 1) if girdi_turu(args.girdi) == "gorsel" else ZamansalTeyit()
    izleyici = NesneIzleyici(dedektor, teyit)
    fps = kaynak_fps(args.girdi)
    kare_no, tespitli_kare = 0, 0

    def islev(kare: np.ndarray) -> np.ndarray:
        nonlocal kare_no, tespitli_kare
        zaman = kare_no / fps if fps else time.monotonic()
        kare_no += 1
        tespitler, onay, eski = izleyici.guncelle(kare, zaman)
        dedektor.ciz(kare, tespitler, teyitli=onay, eski=eski)
        if onay and not eski:
            tespitli_kare += 1
            ozet = ", ".join(f"{t['etiket']} ({t['guven']:.2f})" for t in tespitler)
            print(f"[risk işareti] {ozet} - insan kontrolü önerilir")
        return kare

    cikti = cikti_yolu_olustur(args.girdi, "nesne") if args.kaydet else None
    kare_sayisi = kareleri_isle(args.girdi, islev, cikti, goster=not args.gosterme)
    print(f"[özet] İşlenen kare: {kare_sayisi}, nesne risk işareti olan kare: {tespitli_kare}")
    if cikti:
        print(f"[özet] Çıktı: {cikti}")


if __name__ == "__main__":
    main()
