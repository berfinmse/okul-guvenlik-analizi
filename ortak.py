"""
ortak.py - Tüm modüllerin paylaştığı yardımcı fonksiyonlar.

Bu dosyada:
  * Model dosyalarını ilk kullanımda indirme
  * Girdi türünü (görsel / video / webcam) belirleme
  * Türkçe karakter destekli ekrana metin yazma
  * Görsel, video ve webcam için ortak kare işleme döngüsü
bulunur. Böylece her modül aynı kodu tekrar yazmaz.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
PROJE_KLASORU = Path(__file__).resolve().parent
MODEL_KLASORU = PROJE_KLASORU / "modeller"
CIKTI_KLASORU = PROJE_KLASORU / "ornek_ciktilar"

GORSEL_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_UZANTILARI = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

ESC_TUSU = 27
VARSAYILAN_FPS = 25.0

# OpenCV'nin yerleşik yazı tipi Türkçe harfleri (İ, ı, ş, ğ, ü, ö, ç) çizemez.
# matplotlib her platformda DejaVuSans yazı tipini birlikte getirir; onu kullanırız.
_YAZI_TIPI_ONBELLEGI: dict[int, ImageFont.FreeTypeFont] = {}


# ---------------------------------------------------------------------------
# Model dosyası yönetimi
# ---------------------------------------------------------------------------
def model_dosyasi_hazirla(url: str, dosya_adi: str) -> str:
    """Model dosyası yoksa resmi adresinden indirir, yerel yolunu döndürür."""
    MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
    hedef = MODEL_KLASORU / dosya_adi
    if not hedef.exists():
        print(f"[bilgi] Model indiriliyor: {dosya_adi}")
        gecici = hedef.with_suffix(hedef.suffix + ".part")
        urllib.request.urlretrieve(url, gecici)
        os.replace(gecici, hedef)
    return str(hedef)


# ---------------------------------------------------------------------------
# Girdi türü
# ---------------------------------------------------------------------------
def girdi_turu(girdi: str) -> str:
    """Girdinin 'webcam', 'gorsel' ya da 'video' olduğunu belirler."""
    if str(girdi).isdigit():
        return "webcam"
    uzanti = Path(girdi).suffix.lower()
    if uzanti in GORSEL_UZANTILARI:
        return "gorsel"
    if uzanti in VIDEO_UZANTILARI:
        return "video"
    raise ValueError(f"Desteklenmeyen girdi: {girdi}")


def gorsel_oku(yol: str) -> np.ndarray:
    """Görseli okur. cv2.imread Windows'ta Türkçe karakterli yollarda sorun
    çıkarabildiği için dosyayı önce bayt olarak okuyup çözüyoruz."""
    veri = np.fromfile(yol, dtype=np.uint8)
    kare = cv2.imdecode(veri, cv2.IMREAD_COLOR)
    if kare is None:
        raise FileNotFoundError(f"Görsel okunamadı: {yol}")
    return kare


def gorsel_kaydet(yol: str | Path, kare: np.ndarray) -> None:
    """Görseli kaydeder (Türkçe karakterli yollar için imencode kullanılır)."""
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    basarili, veri = cv2.imencode(yol.suffix or ".jpg", kare)
    if basarili:
        veri.tofile(str(yol))


# ---------------------------------------------------------------------------
# Türkçe metin yazma
# ---------------------------------------------------------------------------
def _yazi_tipi(boyut: int) -> ImageFont.FreeTypeFont:
    """İstenen boyuttaki yazı tipini (önbellekten) döndürür."""
    if boyut not in _YAZI_TIPI_ONBELLEGI:
        try:
            import matplotlib

            yol = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
            _YAZI_TIPI_ONBELLEGI[boyut] = ImageFont.truetype(str(yol), boyut)
        except (ImportError, OSError):
            _YAZI_TIPI_ONBELLEGI[boyut] = ImageFont.load_default()
    return _YAZI_TIPI_ONBELLEGI[boyut]


def metin_yaz(
    kare: np.ndarray,
    metin: str,
    konum: tuple[int, int],
    renk: tuple[int, int, int] = (255, 255, 255),
    boyut: int = 20,
    arka_plan: tuple[int, int, int] | None = (0, 0, 0),
) -> np.ndarray:
    """Kareye Türkçe karakter destekli metin yazar. Renkler BGR sırasındadır."""
    resim = Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
    cizim = ImageDraw.Draw(resim)
    yazi_tipi = _yazi_tipi(boyut)
    x, y = konum
    if arka_plan is not None:
        sol, ust, sag, alt = cizim.textbbox((x, y), metin, font=yazi_tipi)
        cizim.rectangle((sol - 4, ust - 4, sag + 4, alt + 4), fill=arka_plan[::-1])
    cizim.text((x, y), metin, font=yazi_tipi, fill=renk[::-1])
    kare[:] = cv2.cvtColor(np.array(resim), cv2.COLOR_RGB2BGR)
    return kare


# ---------------------------------------------------------------------------
# Ortak kare döngüsü
# ---------------------------------------------------------------------------
def cikti_yolu_olustur(girdi: str, ek: str, uzanti: str | None = None) -> Path:
    """ornek_ciktilar/ içinde girdiye göre bir çıktı dosyası adı üretir."""
    if girdi_turu(girdi) == "webcam":
        ad, varsayilan_uzanti = "webcam", ".mp4"
    else:
        ad, varsayilan_uzanti = Path(girdi).stem, Path(girdi).suffix.lower()
        if varsayilan_uzanti in VIDEO_UZANTILARI:
            varsayilan_uzanti = ".mp4"
    return CIKTI_KLASORU / f"{ad}_{ek}{uzanti or varsayilan_uzanti}"


def kareleri_isle(
    girdi: str,
    islev: Callable[[np.ndarray], np.ndarray],
    cikti_yolu: str | Path | None = None,
    goster: bool = True,
    pencere_adi: str = "Okul Girisi Analizi",
) -> int:
    """Görsel, video veya webcam girdisindeki her kareye `islev` uygular.

    * cikti_yolu verilirse sonuç görsel/video olarak kaydedilir.
    * goster=True ise sonuç pencerede gösterilir; ESC ile çıkılır.
    İşlenen kare sayısını döndürür.
    """
    tur = girdi_turu(girdi)

    # --- Tek görsel ---
    if tur == "gorsel":
        sonuc = islev(gorsel_oku(girdi))
        if cikti_yolu:
            gorsel_kaydet(cikti_yolu, sonuc)
        if goster:
            cv2.imshow(pencere_adi, sonuc)
            print("[bilgi] Kapatmak için bir tuşa basın.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return 1

    # --- Video veya webcam ---
    kaynak = cv2.VideoCapture(int(girdi) if tur == "webcam" else girdi)
    if not kaynak.isOpened():
        raise RuntimeError(f"Kaynak açılamadı: {girdi}")

    fps = kaynak.get(cv2.CAP_PROP_FPS) or VARSAYILAN_FPS
    yazici = None
    kare_sayisi = 0
    try:
        while True:
            okundu, kare = kaynak.read()
            if not okundu:
                break
            sonuc = islev(kare)
            kare_sayisi += 1

            if cikti_yolu:
                if yazici is None:
                    Path(cikti_yolu).parent.mkdir(parents=True, exist_ok=True)
                    yukseklik, genislik = sonuc.shape[:2]
                    yazici = cv2.VideoWriter(
                        str(cikti_yolu),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (genislik, yukseklik),
                    )
                yazici.write(sonuc)

            if goster:
                cv2.imshow(pencere_adi, sonuc)
                if cv2.waitKey(1) & 0xFF == ESC_TUSU:
                    print("[bilgi] ESC ile çıkıldı.")
                    break
    finally:
        kaynak.release()
        if yazici is not None:
            yazici.release()
        if goster:
            cv2.destroyAllWindows()
    return kare_sayisi
