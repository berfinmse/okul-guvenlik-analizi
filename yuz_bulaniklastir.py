"""
yuz_bulaniklastir.py - Gizlilik için yüz tespiti ve bulanıklaştırma.

MediaPipe Face Detector (Tasks API) ile yüzler bulunur ve her yüz bölgesine
cv2.GaussianBlur uygulanır. Fotoğraf, video ve webcam desteklenir.

Uzaktaki küçük yüzler için kare ayrıca parçalara bölünüp taranır. Bu parçalı tarama,
kameraya uzatılmış bir eli yüz sanabilir. Bu yüzden yalnızca parçalarda bulunan, tam karede
görülmeyen ve skoru düşük adaylar MediaPipe el algılayıcısına sorulur: aday kutunun büyük
kısmı el olarak görülüyorsa aday yüz sayılmaz. Gizlilik öncelikli olduğu için kural dar
tutulmuştur; tam karede de görülen veya yüksek skorlu adaylar her zaman bulanıklaştırılır.

Tek başına kullanım:
    python yuz_bulaniklastir.py ornek.jpg
    python yuz_bulaniklastir.py video.mp4 --kaydet
    python yuz_bulaniklastir.py 0            # webcam, ESC ile çıkış
"""

from __future__ import annotations

import argparse

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from ortak import cikti_yolu_olustur, kareleri_isle, model_dosyasi_hazirla

# ---------------------------------------------------------------------------
# Eşik değerleri ve ayarlar
# ---------------------------------------------------------------------------
YUZ_GUVEN_ESIGI = 0.6          # Bu skorun altındaki tespitler yüz sayılmaz
YUZ_KUTU_PAYI = 0.20           # Kutu her yönde bu oranda büyütülür (saç/çene)
BULANIKLIK_ORANI = 0.5         # Çekirdek boyu = yüz genişliği * oran
EN_KUCUK_CEKIRDEK = 15         # Çok küçük yüzlerde bile en az bu kadar bulanıklık

# MediaPipe'ın kısa mesafe modeli kareyi 128x128'e küçültür; uzaktaki küçük
# yüzleri kaçırır. Bu yüzden kare ayrıca örtüşen parçalara bölünüp taranır.
PARCALI_TARAMA = True          # Kapatılırsa daha hızlı ama küçük yüzler kaçabilir
PARCA_ORANLARI = (0.6, 0.4)    # Parça kenarı = karenin kısa kenarı * oran
PARCA_ORTUSME_ORANI = 0.25     # Komşu parçalar arası örtüşme
EN_BUYUK_KUTU_ORANI = 0.6      # Parçanın bu oranından geniş kutu yanlış tespit sayılır
NMS_ESIGI = 0.3                # Çakışan kutuları birleştirme eşiği (IoU)

# Parçalı taramanın eli yüz sanmasına karşı el kontrolü
EL_KONTROLU = True             # Kapatılırsa her aday yüz sayılır
EL_KONTROL_SKOR_SINIRI = 0.8   # Yalnızca bu skorun altındaki parça adayları kontrol edilir
EL_KAPSAMA_ESIGI = 0.4         # El, aday kutunun bu oranından fazlasını kaplıyorsa aday elenir
EL_BAGLAM_ORANI = 2.0          # El algılayıcıya aday kutunun bu kat genişliğinde bölge verilir
EL_EN_KUCUK_KIRPMA = 256       # Küçük bölgeler bu boyuta büyütülür
TAM_KARE_ORTUSME = 0.3         # Tam karedeki bir tespitle bu IoU'dan fazla örtüşen aday doğrulanmış sayılır

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)
MODEL_DOSYASI = "blaze_face_short_range.tflite"
EL_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
EL_MODEL_DOSYASI = "hand_landmarker.task"


def _iou(a: tuple, b: tuple) -> float:
    """İki (x1, y1, x2, y2) kutusunun kesişim / birleşim oranı."""
    kx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ky = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    kesisim = kx * ky
    birlesim = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


class YuzBulaniklastirici:
    """Karedeki yüzleri bulup bulanıklaştıran sınıf."""

    def __init__(self, guven_esigi: float = YUZ_GUVEN_ESIGI, parcali_tarama: bool = PARCALI_TARAMA):
        self.guven_esigi = guven_esigi
        self.parcali_tarama = parcali_tarama
        secenekler = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_dosyasi_hazirla(MODEL_URL, MODEL_DOSYASI)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=guven_esigi,
        )
        self.dedektor = vision.FaceDetector.create_from_options(secenekler)
        self._el_dedektoru = None   # Yalnızca gerektiğinde yüklenir

    # -------------------------------------------------------------------
    def _bolgede_ara(self, rgb: np.ndarray, x0: int, y0: int, parca: bool) -> list[tuple[int, int, int, int, float]]:
        """Verilen RGB bölgede yüz arar; kutuları tam kare koordinatına çevirir."""
        goruntu = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        sonuc = self.dedektor.detect(goruntu)
        kutular = []
        for tespit in sonuc.detections:
            skor = tespit.categories[0].score if tespit.categories else 0.0
            k = tespit.bounding_box
            if skor < self.guven_esigi:
                continue
            # Parçanın neredeyse tamamını kaplayan kutular tipik yanlış tespittir
            if parca and k.width > rgb.shape[1] * EN_BUYUK_KUTU_ORANI:
                continue
            kutular.append((x0 + k.origin_x, y0 + k.origin_y, k.width, k.height, skor))
        return kutular

    @staticmethod
    def _parca_baslangiclari(uzunluk: int, parca: int, adim: int) -> list[int]:
        """Bir eksen boyunca örtüşen parçaların başlangıç noktaları (son parça kenara dayanır)."""
        baslangiclar = list(range(0, max(1, uzunluk - parca + 1), adim))
        if baslangiclar[-1] + parca < uzunluk:
            baslangiclar.append(uzunluk - parca)
        return baslangiclar

    def _el_kapsamasi(self, rgb: np.ndarray, kutu: tuple[int, int, int, int]) -> float:
        """Aday kutunun ne kadarının el olarak görüldüğünü (0-1) döndürür."""
        if self._el_dedektoru is None:
            self._el_dedektoru = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_dosyasi_hazirla(EL_MODEL_URL, EL_MODEL_DOSYASI)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=2,
            ))
        x1, y1, x2, y2 = kutu
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        yari = max(x2 - x1, y2 - y1) * EL_BAGLAM_ORANI / 2
        a1, b1 = int(max(0, cx - yari)), int(max(0, cy - yari))
        a2, b2 = int(min(rgb.shape[1], cx + yari)), int(min(rgb.shape[0], cy + yari))
        kirpma = rgb[b1:b2, a1:a2]
        if kirpma.size == 0:
            return 0.0
        olcek = max(1.0, EL_EN_KUCUK_KIRPMA / min(kirpma.shape[:2]))
        if olcek > 1:
            kirpma = cv2.resize(kirpma, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_CUBIC)
        sonuc = self._el_dedektoru.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(kirpma)))

        en_yuksek = 0.0
        alan = (x2 - x1) * (y2 - y1)
        for noktalar in sonuc.hand_landmarks:
            xs = [a1 + n.x * kirpma.shape[1] / olcek for n in noktalar]
            ys = [b1 + n.y * kirpma.shape[0] / olcek for n in noktalar]
            kx = max(0, min(max(xs), x2) - max(min(xs), x1))
            ky = max(0, min(max(ys), y2) - max(min(ys), y1))
            en_yuksek = max(en_yuksek, kx * ky / alan if alan else 0.0)
        return en_yuksek

    def yuzleri_bul(self, kare: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Karedeki yüzlerin (x1, y1, x2, y2) kutularını döndürür."""
        yukseklik, genislik = kare.shape[:2]
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)

        # 1) Kareyi bütün olarak tara (yakındaki büyük yüzler)
        adaylar = self._bolgede_ara(rgb, 0, 0, parca=False)
        tam_kare_sayisi = len(adaylar)   # İlk adaylar tam kareden gelir
        tam_kare_kutulari = [(x, y, x + w, y + h) for x, y, w, h, _ in adaylar]

        # 2) Uzaktaki küçük yüzler için örtüşen parçalarda da tara
        if self.parcali_tarama:
            for oran in PARCA_ORANLARI:
                parca = int(min(yukseklik, genislik) * oran)
                if parca < 128:  # Modelin girdi boyutundan küçük parça anlamsız
                    continue
                adim = max(1, int(parca * (1 - PARCA_ORTUSME_ORANI)))
                for y0 in self._parca_baslangiclari(yukseklik, parca, adim):
                    for x0 in self._parca_baslangiclari(genislik, parca, adim):
                        bolge = rgb[y0:y0 + parca, x0:x0 + parca]
                        adaylar += self._bolgede_ara(bolge, x0, y0, parca=True)

        if not adaylar:
            return []

        # 3) Çakışan kutuları NMS ile tekilleştir
        kutular = [[x, y, w, h] for x, y, w, h, _ in adaylar]
        skorlar = [s for *_, s in adaylar]
        secilenler = cv2.dnn.NMSBoxes(kutular, skorlar, self.guven_esigi, NMS_ESIGI)

        sonuc = []
        for i in np.array(secilenler).flatten():
            i = int(i)
            x, y, w, h = kutular[i]
            pay_x, pay_y = int(w * YUZ_KUTU_PAYI), int(h * YUZ_KUTU_PAYI)
            x1, y1 = max(0, x - pay_x), max(0, y - pay_y)
            x2, y2 = min(genislik, x + w + pay_x), min(yukseklik, y + h + pay_y)
            if not (x2 > x1 and y2 > y1):
                continue
            # 4) Yalnızca parçalarda bulunan düşük skorlu adaylar: el mi?
            if EL_KONTROLU and i >= tam_kare_sayisi and skorlar[i] < EL_KONTROL_SKOR_SINIRI:
                tam_karede_var = any(_iou((x, y, x + w, y + h), t) > TAM_KARE_ORTUSME for t in tam_kare_kutulari)
                if not tam_karede_var and self._el_kapsamasi(rgb, (x1, y1, x2, y2)) > EL_KAPSAMA_ESIGI:
                    continue
            sonuc.append((x1, y1, x2, y2))
        return sonuc

    @staticmethod
    def bulaniklastir(kare: np.ndarray, kutular: list[tuple[int, int, int, int]]) -> np.ndarray:
        """Verilen kutulara yüz boyutuna göre ayarlanan Gauss bulanıklığı uygular."""
        for x1, y1, x2, y2 in kutular:
            bolge = kare[y1:y2, x1:x2]
            cekirdek = max(EN_KUCUK_CEKIRDEK, int((x2 - x1) * BULANIKLIK_ORANI))
            cekirdek += (cekirdek + 1) % 2  # GaussianBlur tek sayı ister
            kare[y1:y2, x1:x2] = cv2.GaussianBlur(bolge, (cekirdek, cekirdek), 0)
        return kare

    def isle(self, kare: np.ndarray) -> tuple[np.ndarray, int]:
        """Kareyi yerinde bulanıklaştırır; (kare, yüz sayısı) döndürür."""
        kutular = self.yuzleri_bul(kare)
        return self.bulaniklastir(kare, kutular), len(kutular)

    def kapat(self) -> None:
        self.dedektor.close()
        if self._el_dedektoru is not None:
            self._el_dedektoru.close()


# ---------------------------------------------------------------------------
# Komut satırı
# ---------------------------------------------------------------------------
def arguman_ayristir() -> argparse.Namespace:
    ayristirici = argparse.ArgumentParser(description="Yüzleri bulanıklaştırır (gizlilik).")
    ayristirici.add_argument("girdi", help="Görsel yolu, video yolu veya webcam için 0")
    ayristirici.add_argument("--kaydet", action="store_true", help="Çıktıyı ornek_ciktilar/ içine kaydet")
    ayristirici.add_argument("--gosterme", action="store_true", help="Pencere açma (sunucu/test için)")
    ayristirici.add_argument("--guven", type=float, default=YUZ_GUVEN_ESIGI, help="Yüz güven eşiği")
    return ayristirici.parse_args()


def main() -> None:
    args = arguman_ayristir()
    bulaniklastirici = YuzBulaniklastirici(guven_esigi=args.guven)
    toplam_yuz = 0

    def islev(kare: np.ndarray) -> np.ndarray:
        nonlocal toplam_yuz
        kare, yuz_sayisi = bulaniklastirici.isle(kare)
        toplam_yuz += yuz_sayisi
        return kare

    cikti = cikti_yolu_olustur(args.girdi, "bulanik") if args.kaydet else None
    try:
        kare_sayisi = kareleri_isle(args.girdi, islev, cikti, goster=not args.gosterme)
    finally:
        bulaniklastirici.kapat()

    print(f"[özet] İşlenen kare: {kare_sayisi}, bulanıklaştırılan yüz (toplam): {toplam_yuz}")
    if cikti:
        print(f"[özet] Çıktı: {cikti}")


if __name__ == "__main__":
    main()
