"""
pose_analizi.py - MediaPipe Pose ile alışılmadık kol duruşu analizi (DENEYSEL).

Fikir: Yürüyen bir kişide iki kol da doğal olarak salınır. Bir kol uzun süre bele
yakın ve hareketsiz dururken diğer kol normal salınıyorsa bu durum, bir insanın
bakması için zayıf bir risk işaretidir. Tek başına hiçbir anlam taşımaz; çanta
taşıma, sakatlık, telefon gibi pek çok masum açıklaması olabilir.

Yöntem:
  1. Omuz, kalça ve bilek noktaları alınır. Görünürlük düşükse kare atlanır.
  2. Gövde boyu = omuz ortası ile kalça ortası arasındaki mesafe.
  3. Bilek-kalça mesafesi gövde boyuna bölünerek normalize edilir (bele yakınlık).
  4. Bilek konumu kalça ortasına göre, gövde boyu biriminde tutulur; böylece
     kişinin yürümesi kol salınımı sanılmaz. Son ~1.2 saniyedeki (25 fps'te ~30 kare)
     standart sapma kol salınımını verir.
  5. Yalnızca TEK kol bele yakın + sabit ve diğer kol salınıyorsa aday kare sayılır.
     İki kol birden sabitse (eller cepte, kollar kavuşturulmuş) uyarı verilmez.
  6. Aday durum ~0.8 saniye (25 fps'te ~20 kare) kesintisiz sürerse risk işareti üretilir.

Ani kol hareketi (ikinci, bağımsız kural):
  * Bilek konumu omuz ortasına göre, gövde boyu biriminde izlenir (kişinin yürümesi
    hareket sayılmaz). Son ~0.35 saniyede alınan yol / 0.35 sn = bilek hızı (kare hızı
    düşükse son iki kare arasındaki yol kullanılır).
  * Hız ANI_HAREKET_ESIGI'ni aşarsa ve bilek en az ANI_EN_AZ_YOL kadar yol aldıysa
    "ani kol hareketi" risk işareti oluşur ve ANI_TUTMA_SANIYE boyunca ekranda kalır.
  * Kalçalar görünmüyorsa (kameraya yakın durma) gövde boyu omuz genişliğinden tahmin
    edilir; böylece bu kural yakın mesafede de çalışır. Hızlı harekette bilek bulanıklaştığı
    için daha düşük bir görünürlük eşiği kullanılır.
  * El sallama, selamlaşma, bir şey fırlatıp yakalama gibi masum hareketler de bu işareti
    üretebilir; işaret yalnızca bir insanın bakması içindir.

Pencereler kare sayısı yerine SANİYE cinsindendir: canlı kamerada analiz yavaş olsa
(ör. saniyede 5 kare) bile aynı davranış elde edilir. Zaman verilmezse kareler 25 fps
kabul edilir.

Tek başına kullanım:
    python pose_analizi.py video.mp4
    python pose_analizi.py 0 --kaydet
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from ortak import cikti_yolu_olustur, kareleri_isle, kaynak_fps, metin_yaz, model_dosyasi_hazirla

# ---------------------------------------------------------------------------
# Eşik değerleri ve ayarlar
# ---------------------------------------------------------------------------
GORUNURLUK_ESIGI = 0.5        # Omuz/kalça/bilek görünürlüğü bunun altındaysa kare atlanır
BEL_YAKINLIK_ESIGI = 0.35     # bilek-kalça mesafesi / gövde boyu < eşik -> bele yakın
SABITLIK_ESIGI = 0.04         # salınım (std, gövde boyu biriminde) < eşik -> kol sabit
SALINIM_ESIGI = 0.07          # salınım > eşik -> kol normal salınıyor
VARSAYILAN_FPS = 25.0         # Zaman bilgisi verilmezse kabul edilen kare hızı
PENCERE_SANIYE = 1.2          # Salınım hesabındaki süre (25 fps'te ~30 kare)
EN_AZ_ORNEK = 6               # Salınım için pencerede gereken en az ölçüm
EN_AZ_PENCERE_ORANI = 0.6     # Pencerenin en az bu kadarı dolmadan salınım hesaplanmaz
ARDISIK_SANIYE = 0.8          # Aday durum bu kadar sürerse risk işareti (25 fps'te ~20 kare)
SIFIRLAMA_SANIYE = 1.0        # Kişi bu kadar süre görünmezse geçmiş silinir

# Ani kol hareketi
ANI_HAREKET_ESIGI = 2.0       # Bilek hızı (gövde boyu / sn) bunu aşarsa ani hareket
ANI_EN_AZ_YOL = 0.5           # ...ve pencerede en az bu kadar yol (gövde boyu) alınmışsa
ANI_PENCERE_SANIYE = 0.35     # Hızın ölçüldüğü kısa pencere
ANI_EN_UZUN_ARALIK = 0.7      # Kare hızı düşükse önceki ölçüm bu kadar eski olabilir
ANI_GORUNURLUK_ESIGI = 0.3    # Hızlı harekette bilek bulanıklaşır; daha düşük eşik
ANI_TUTMA_SANIYE = 2.0        # Ani hareket işareti bu kadar süre ekranda kalır
OMUZ_GOVDE_ORANI = 1.4        # Kalçalar görünmezse: gövde boyu ≈ omuz genişliği × 1.4
OLCEK_YUMUSATMA = 0.3         # Ölçek değişimine tepki oranı (yana dönünce sıçramasın)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_DOSYASI = "pose_landmarker_lite.task"

# MediaPipe Pose nokta numaraları (kişinin kendi sol/sağı)
NOKTALAR = {
    "sol_omuz": 11, "sag_omuz": 12,
    "sol_bilek": 15, "sag_bilek": 16,
    "sol_kalca": 23, "sag_kalca": 24,
}
CIZGILER = [
    ("sol_omuz", "sag_omuz"), ("sol_kalca", "sag_kalca"),
    ("sol_omuz", "sol_kalca"), ("sag_omuz", "sag_kalca"),
    ("sol_omuz", "sol_bilek"), ("sag_omuz", "sag_bilek"),
]


@dataclass
class PozEsikleri:
    """Arayüzden değiştirilebilen poz eşikleri."""
    bel_yakinlik: float = BEL_YAKINLIK_ESIGI
    sabitlik: float = SABITLIK_ESIGI
    salinim: float = SALINIM_ESIGI
    ardisik_saniye: float = ARDISIK_SANIYE
    ani_hareket: float = ANI_HAREKET_ESIGI


@dataclass
class PozSonucu:
    """Bir karenin poz analizi sonucu."""
    durum: str = "kisi_yok"   # kisi_yok | atlandi | isiniyor | normal | aday | risk
    risk: bool = False                           # kol duruşu risk işareti
    ardisik: float = 0.0                         # aday durumun süresi (saniye)
    kollar: dict = field(default_factory=dict)   # {'sol': {...}, 'sag': {...}}
    noktalar: dict | None = None                 # piksel koordinatları (çizim için)
    ani_hareket: bool = False                    # ani kol hareketi risk işareti (tutma süresi dahil)
    bilek_hizi: float = 0.0                      # bu karedeki en yüksek bilek hızı (gövde boyu / sn)


# ---------------------------------------------------------------------------
# Karar mantığı (MediaPipe'tan bağımsız, sentetik veriyle test edilebilir)
# ---------------------------------------------------------------------------
class KolDurusAnalizcisi:
    """Nokta dizisinden kol duruşunu kare kare izleyen sınıf."""

    def __init__(self, esikler: PozEsikleri | None = None):
        self.esikler = esikler or PozEsikleri()
        # Her kol için (zaman, normalize bilek konumu) çiftleri
        self.gecmis: dict[str, deque] = {"sol": deque(), "sag": deque()}
        self.aday_baslangic: float | None = None
        self.son_gorulme: float | None = None
        self._kare_sayaci = 0
        # Ani hareket için: her bilek için (zaman, omuz ortasına göre konum) izi
        self.bilek_izi: dict[str, deque] = {"sol": deque(), "sag": deque()}
        self._olcek: float | None = None
        self._ani_son_olcum: float | None = None
        self.son_ani_hareket: float | None = None

    def sifirla(self) -> None:
        """Yalnızca duruş kuralının geçmişini siler (ani hareket izi ayrı tutulur)."""
        for kuyruk in self.gecmis.values():
            kuyruk.clear()
        self.aday_baslangic = None
        self.son_gorulme = None

    def _aday_suresi(self, zaman: float) -> float:
        return 0.0 if self.aday_baslangic is None else zaman - self.aday_baslangic

    def guncelle(self, noktalar: dict | None, zaman: float | None = None) -> PozSonucu:
        """noktalar: {'sol_omuz': (x, y, gorunurluk), ...} piksel cinsinden ya da None.
        zaman: saniye; verilmezse kareler VARSAYILAN_FPS hızında kabul edilir."""
        if zaman is None:
            zaman = self._kare_sayaci / VARSAYILAN_FPS
        self._kare_sayaci += 1

        # İki kural bağımsızdır: ani hareket, duruş analizi kareyi atlasa bile çalışır
        ani, hiz = self._ani_hareket_guncelle(noktalar, zaman)
        sonuc = self._durus_guncelle(noktalar, zaman)
        sonuc.ani_hareket, sonuc.bilek_hizi = ani, hiz
        return sonuc

    def _olcek_hesapla(self, n: dict, omuz_orta: np.ndarray) -> float:
        """Gövde boyu; kalçalar görünmüyorsa omuz genişliğinden tahmin edilir. Yumuşatılır."""
        if all(n[a][2] >= GORUNURLUK_ESIGI for a in ("sol_kalca", "sag_kalca")):
            kalca_orta = (np.array(n["sol_kalca"][:2]) + np.array(n["sag_kalca"][:2])) / 2
            olcek = float(np.linalg.norm(omuz_orta - kalca_orta))
        else:
            olcek = float(np.linalg.norm(np.array(n["sol_omuz"][:2]) - np.array(n["sag_omuz"][:2])))
            olcek *= OMUZ_GOVDE_ORANI
        if self._olcek is None:
            self._olcek = olcek
        else:
            # Yana dönünce omuz genişliği daralır; ani küçülmeyi sınırlayıp yumuşatırız
            olcek = max(olcek, 0.6 * self._olcek)
            self._olcek += OLCEK_YUMUSATMA * (olcek - self._olcek)
        return self._olcek

    def _ani_hareket_guncelle(self, noktalar: dict | None, zaman: float) -> tuple[bool, float]:
        """Bileklerin omuz ortasına göre hızını ölçer. (işaret aktif mi, en yüksek hız) döndürür."""
        en_yuksek = 0.0     # gösterim için en yüksek bilek hızı
        tetiklendi = False
        if noktalar is not None and all(noktalar[a][2] >= ANI_GORUNURLUK_ESIGI
                                        for a in ("sol_omuz", "sag_omuz")):
            # Kişi uzun süre görünmediyse (yeni biri gelmiş olabilir) ölçek sıfırdan hesaplanır
            if self._ani_son_olcum is None or zaman - self._ani_son_olcum >= SIFIRLAMA_SANIYE:
                self._olcek = None
            self._ani_son_olcum = zaman
            omuz_orta = (np.array(noktalar["sol_omuz"][:2]) + np.array(noktalar["sag_omuz"][:2])) / 2
            olcek = self._olcek_hesapla(noktalar, omuz_orta)
            if olcek > 1e-6:
                for taraf in ("sol", "sag"):
                    x, y, gorunurluk = noktalar[f"{taraf}_bilek"]
                    if gorunurluk < ANI_GORUNURLUK_ESIGI:
                        continue
                    konum = (np.array([x, y], dtype=float) - omuz_orta) / olcek
                    kuyruk = self.bilek_izi[taraf]
                    kuyruk.append((zaman, konum))
                    # Pencere dışındaki ölçümler silinir; düşük kare hızında (ör. 2 kare/sn)
                    # hız hesaplanabilsin diye bir önceki ölçüm ANI_EN_UZUN_ARALIK'a kadar tutulur
                    while len(kuyruk) > 2 and zaman - kuyruk[0][0] > ANI_PENCERE_SANIYE:
                        kuyruk.popleft()
                    while len(kuyruk) > 1 and zaman - kuyruk[0][0] > ANI_EN_UZUN_ARALIK:
                        kuyruk.popleft()
                    eski_zaman, eski_konum = kuyruk[0]
                    sure = zaman - eski_zaman
                    if sure >= 0.05:
                        yol = float(np.linalg.norm(konum - eski_konum))
                        # Hız = son pencerede (kare hızı düşükse son iki kare arasında) alınan yol /
                        # pencere süresi. Düşük kare hızında gerçek hız ölçülemez; bu tanımla eşik
                        # 25 kare/sn'de de 2 kare/sn'de de aynı anlama gelir
                        hiz = yol / ANI_PENCERE_SANIYE
                        en_yuksek = max(en_yuksek, hiz)
                        # Kısa titreşimler (küçük yol) hızlı görünse de sayılmaz
                        if yol >= ANI_EN_AZ_YOL and hiz > self.esikler.ani_hareket:
                            tetiklendi = True

        if tetiklendi:
            self.son_ani_hareket = zaman
        aktif = self.son_ani_hareket is not None and zaman - self.son_ani_hareket <= ANI_TUTMA_SANIYE
        return aktif, en_yuksek

    def _durus_guncelle(self, noktalar: dict | None, zaman: float) -> PozSonucu:
        """Kol duruşu kuralı: tek kol belde sabit, diğeri salınıyor."""
        if noktalar is None:
            return self._atla("kisi_yok", None, zaman)

        # 1) Görünürlük kontrolü: gerekli noktalardan biri bile düşükse kareyi atla
        if any(noktalar[ad][2] < GORUNURLUK_ESIGI for ad in NOKTALAR):
            return self._atla("atlandi", noktalar, zaman)
        self.son_gorulme = zaman

        p = {ad: np.array(noktalar[ad][:2], dtype=float) for ad in NOKTALAR}
        omuz_orta = (p["sol_omuz"] + p["sag_omuz"]) / 2
        kalca_orta = (p["sol_kalca"] + p["sag_kalca"]) / 2

        # 2) Gövde boyu (normalize etmek için ölçek)
        govde = float(np.linalg.norm(omuz_orta - kalca_orta))
        if govde < 1e-6:
            return self._atla("atlandi", noktalar, zaman)

        # 3-4) Her kol için bele yakınlık ve salınım
        kollar = {}
        for taraf in ("sol", "sag"):
            bilek = p[f"{taraf}_bilek"]
            bel_mesafe = float(np.linalg.norm(bilek - p[f"{taraf}_kalca"])) / govde
            kuyruk = self.gecmis[taraf]
            kuyruk.append((zaman, (bilek - kalca_orta) / govde))
            while kuyruk and zaman - kuyruk[0][0] > PENCERE_SANIYE:
                kuyruk.popleft()   # Pencere dışına çıkan eski ölçümler silinir

            salinim = None
            kapsanan = zaman - kuyruk[0][0]
            if len(kuyruk) >= EN_AZ_ORNEK and kapsanan >= PENCERE_SANIYE * EN_AZ_PENCERE_ORANI:
                dizi = np.array([konum for _, konum in kuyruk])
                salinim = float(np.sqrt(dizi.var(axis=0).sum()))

            kollar[taraf] = {
                "bel_mesafe": bel_mesafe,
                "salinim": salinim,
                "bele_yakin": bel_mesafe < self.esikler.bel_yakinlik,
                "sabit": salinim is not None and salinim < self.esikler.sabitlik,
                "saliniyor": salinim is not None and salinim > self.esikler.salinim,
            }

        if kollar["sol"]["salinim"] is None:
            self.aday_baslangic = None
            return PozSonucu("isiniyor", False, 0.0, kollar, noktalar)

        # 5) Yalnızca tek kol bele yakın+sabit VE diğer kol salınıyorsa aday
        def sabit_belde(k: dict) -> bool:
            return k["bele_yakin"] and k["sabit"]

        sol, sag = kollar["sol"], kollar["sag"]
        aday = (sabit_belde(sol) and not sabit_belde(sag) and sag["saliniyor"]) or \
               (sabit_belde(sag) and not sabit_belde(sol) and sol["saliniyor"])

        # 6) Aday durumun kesintisiz süresi
        if aday:
            if self.aday_baslangic is None:
                self.aday_baslangic = zaman
        else:
            self.aday_baslangic = None
        sure = self._aday_suresi(zaman)
        risk = aday and sure >= self.esikler.ardisik_saniye
        durum = "risk" if risk else ("aday" if aday else "normal")
        return PozSonucu(durum, risk, sure, kollar, noktalar)

    def _atla(self, durum: str, noktalar: dict | None, zaman: float) -> PozSonucu:
        """Kareyi atlar. Kişi SIFIRLAMA_SANIYE boyunca görünmezse geçmiş silinir."""
        if self.son_gorulme is None or zaman - self.son_gorulme >= SIFIRLAMA_SANIYE:
            self.sifirla()
        return PozSonucu(durum, False, self._aday_suresi(zaman), {}, noktalar)


# ---------------------------------------------------------------------------
# MediaPipe sarmalayıcı
# ---------------------------------------------------------------------------
class PozAnalizci:
    """MediaPipe PoseLandmarker ile noktaları çıkarıp KolDurusAnalizcisi'ne verir."""

    def __init__(self, esikler: PozEsikleri | None = None):
        secenekler = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_dosyasi_hazirla(MODEL_URL, MODEL_DOSYASI)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self.dedektor = vision.PoseLandmarker.create_from_options(secenekler)
        self.analizci = KolDurusAnalizcisi(esikler)
        self.son_zaman_ms = -1

    def noktalari_al(self, kare: np.ndarray, zaman: float) -> dict | None:
        """Karedeki kişinin gerekli noktalarını piksel cinsinden döndürür."""
        yukseklik, genislik = kare.shape[:2]
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        goruntu = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO modu kesin artan zaman damgası (ms) ister
        self.son_zaman_ms = max(self.son_zaman_ms + 1, int(zaman * 1000))
        sonuc = self.dedektor.detect_for_video(goruntu, self.son_zaman_ms)
        if not sonuc.pose_landmarks:
            return None
        isaretler = sonuc.pose_landmarks[0]
        return {
            ad: (isaretler[i].x * genislik, isaretler[i].y * yukseklik, isaretler[i].visibility or 0.0)
            for ad, i in NOKTALAR.items()
        }

    def analiz_et(self, kare: np.ndarray, zaman: float | None = None) -> PozSonucu:
        """zaman: saniye (video için kare_no / fps, webcam için gerçek zaman)."""
        if zaman is None:
            zaman = self.analizci._kare_sayaci / VARSAYILAN_FPS
        return self.analizci.guncelle(self.noktalari_al(kare, zaman), zaman)

    @staticmethod
    def ciz(kare: np.ndarray, sonuc: PozSonucu) -> np.ndarray:
        """İskelet noktalarını ve poz durumunu kareye çizer."""
        if sonuc.noktalar:
            riskli = sonuc.risk or sonuc.ani_hareket
            renk = (0, 0, 255) if riskli else ((0, 200, 255) if sonuc.durum == "aday" else (0, 220, 0))
            nokta = {ad: (int(x), int(y)) for ad, (x, y, _) in sonuc.noktalar.items()}
            for a, b in CIZGILER:
                cv2.line(kare, nokta[a], nokta[b], renk, 2)
            for xy in nokta.values():
                cv2.circle(kare, xy, 5, renk, -1)

        aciklama = {
            "kisi_yok": "kişi bulunamadı",
            "atlandi": "kalça/bilek net değil, kol duruşu atlandı",
            "isiniyor": "hareket geçmişi toplanıyor",
            "normal": "olağan",
            "aday": f"izleniyor ({sonuc.ardisik:.1f} sn)",
            "risk": "risk işareti",
        }[sonuc.durum]
        yukseklik = kare.shape[0]
        if sonuc.ani_hareket:
            aciklama = "ani kol hareketi (risk işareti)" + (", kol duruşu" if sonuc.durum == "risk" else "")
        hiz = f" | bilek hızı {sonuc.bilek_hizi:.1f}" if sonuc.noktalar else ""
        metin_yaz(kare, f"Poz (deneysel): {aciklama}{hiz}", (10, yukseklik - 30), boyut=16)
        return kare

    def isle(self, kare: np.ndarray, zaman: float | None = None) -> tuple[np.ndarray, PozSonucu]:
        sonuc = self.analiz_et(kare, zaman)
        return self.ciz(kare, sonuc), sonuc

    def kapat(self) -> None:
        self.dedektor.close()


# ---------------------------------------------------------------------------
# Komut satırı
# ---------------------------------------------------------------------------
def arguman_ayristir() -> argparse.Namespace:
    ayristirici = argparse.ArgumentParser(description="Kol duruşu analizi (deneysel).")
    ayristirici.add_argument("girdi", help="Görsel yolu, video yolu veya webcam için 0")
    ayristirici.add_argument("--kaydet", action="store_true", help="Çıktıyı ornek_ciktilar/ içine kaydet")
    ayristirici.add_argument("--gosterme", action="store_true", help="Pencere açma (sunucu/test için)")
    return ayristirici.parse_args()


def main() -> None:
    args = arguman_ayristir()
    analizci = PozAnalizci()
    fps = kaynak_fps(args.girdi)   # webcam için None: gerçek zaman kullanılır
    kare_no, risk_kare = 0, 0

    def islev(kare: np.ndarray) -> np.ndarray:
        nonlocal kare_no, risk_kare
        zaman = kare_no / fps if fps else time.monotonic()
        kare_no += 1
        kare, sonuc = analizci.isle(kare, zaman)
        risk_kare += int(sonuc.risk or sonuc.ani_hareket)
        return kare

    cikti = cikti_yolu_olustur(args.girdi, "poz") if args.kaydet else None
    try:
        kare_sayisi = kareleri_isle(args.girdi, islev, cikti, goster=not args.gosterme)
    finally:
        analizci.kapat()
    print(f"[özet] İşlenen kare: {kare_sayisi}, poz risk işaretli kare: {risk_kare}")


if __name__ == "__main__":
    main()
