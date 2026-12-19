"""
veri_topla.py - İnce ayar için kendi oyuncak nesnelerinizden görüntü toplama aracı.

Webcam (veya bir video) açılır ve belirli aralıklarla kare kaydedilir. Kaydedilen
karelerde yüzler bulanıklaştırılır (gizlilik); ekrandaki yardım yazıları kayda girmez.
Toplanan kareler Roboflow'a yüklenip etiketlenir (bkz. egitim_colab.md, "Kendi veri setiniz").

Yalnızca oyuncak, plastik veya maket nesneler kullanın.

Kullanım:
    python veri_topla.py --sinif oyuncak_silah --adet 200
    python veri_topla.py --sinif oyuncak_bicak --adet 200 --aralik 0.5
    python veri_topla.py --sinif negatif --adet 100        # telefon, cüzdan, boş el...
    python veri_topla.py --sinif oyuncak_silah --kaynak kayit.mp4

Tuşlar: BOŞLUK = duraklat / devam, ESC = bitir
"""

from __future__ import annotations

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import cv2

from ortak import PROJE_KLASORU, CanliKamera, gorsel_kaydet, metin_yaz

# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------
VERI_KLASORU = PROJE_KLASORU / "veri_seti" / "ham"   # .gitignore içinde
VARSAYILAN_ADET = 200          # Sınıf başına önerilen en az kare sayısı
VARSAYILAN_ARALIK = 0.4        # İki kayıt arası süre (saniye); benzer kareleri azaltır
GERI_SAYIM = 3                 # Kayda başlamadan önceki hazırlık süresi (saniye)
ESC_TUSU, BOSLUK_TUSU = 27, 32

IPUCLARI = [
    "Nesneyi farklı açılardan ve mesafelerden gösterin",
    "Bazen kısmen elinizle örtün, bazen yakın / uzak tutun",
    "Işığı ve arka planı değiştirin (pencere, duvar, koridor)",
]


def arguman_ayristir() -> argparse.Namespace:
    a = argparse.ArgumentParser(description="İnce ayar için oyuncak nesne görüntüsü toplar.")
    a.add_argument("--sinif", required=True,
                   help="Klasör adı olarak kullanılır, ör. oyuncak_silah, oyuncak_bicak, negatif")
    a.add_argument("--kaynak", default="0", help="Webcam numarası (varsayılan 0) veya video yolu")
    a.add_argument("--adet", type=int, default=VARSAYILAN_ADET, help="Kaydedilecek kare sayısı")
    a.add_argument("--aralik", type=float, default=VARSAYILAN_ARALIK, help="Kayıtlar arası saniye")
    a.add_argument("--yuz-acik", action="store_true",
                   help="Yüzleri bulanıklaştırma (önerilmez; yalnızca yüz içermeyen çekimler için)")
    a.add_argument("--gosterme", action="store_true", help="Pencere açma (test için)")
    return a.parse_args()


def main() -> None:
    args = arguman_ayristir()
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.sinif):
        raise SystemExit("--sinif yalnızca harf, rakam ve alt çizgi içermeli (ör. oyuncak_silah).")

    bulaniklastirici = None
    if not args.yuz_acik:
        from yuz_bulaniklastir import YuzBulaniklastirici
        bulaniklastirici = YuzBulaniklastirici()

    webcam = args.kaynak.isdigit()
    # Webcam ayrı iş parçacığında okunur: yüz bulanıklaştırma yavaş olsa da görüntü geriden gelmez
    kaynak = CanliKamera(int(args.kaynak)) if webcam else cv2.VideoCapture(args.kaynak)
    if not kaynak.isOpened():
        raise SystemExit(f"Kaynak açılamadı: {args.kaynak}")

    # Oturum kimliği dosya adına yazılır: aynı çekimin kareleri eğitim ve test kümesine
    # birlikte düşmesin diye Roboflow'da oturuma göre bölmek mümkün olur.
    oturum = datetime.now().strftime("%Y%m%d_%H%M%S")
    hedef = VERI_KLASORU / args.sinif
    hedef.mkdir(parents=True, exist_ok=True)

    # Video kaynağında süre yerine kare adımı kullanılır
    fps = kaynak.get(cv2.CAP_PROP_FPS) or 25.0
    kare_adimi = max(1, round(args.aralik * fps))

    kaydedilen, kare_no, duraklatildi = 0, 0, False
    baslangic = time.time()
    son_kayit = 0.0
    print(f"[bilgi] Kayıt klasörü: {hedef}")
    try:
        while kaydedilen < args.adet:
            okundu, kare = kaynak.read()
            if not okundu:
                break
            kare_no += 1
            if webcam:
                kare = cv2.flip(kare, 1)  # Ayna görüntüsü
            if bulaniklastirici:
                kare, _ = bulaniklastirici.isle(kare)

            hazir = (time.time() - baslangic) >= GERI_SAYIM if webcam else True
            zamani_geldi = (time.time() - son_kayit >= args.aralik) if webcam else (kare_no % kare_adimi == 0)
            if hazir and zamani_geldi and not duraklatildi:
                gorsel_kaydet(hedef / f"{args.sinif}_{oturum}_{kaydedilen:04d}.jpg", kare)
                kaydedilen += 1
                son_kayit = time.time()

            if not args.gosterme:
                ekran = kare.copy()
                if not hazir:
                    durum = f"Hazırlanın: {GERI_SAYIM - int(time.time() - baslangic)}"
                elif duraklatildi:
                    durum = f"DURAKLATILDI ({kaydedilen}/{args.adet})  BOŞLUK: devam"
                else:
                    durum = f"Kaydediliyor: {kaydedilen}/{args.adet}   [{args.sinif}]"
                metin_yaz(ekran, durum, (10, 10), boyut=20, arka_plan=(0, 0, 160))
                metin_yaz(ekran, IPUCLARI[(kaydedilen // 40) % len(IPUCLARI)], (10, 46), boyut=15)
                metin_yaz(ekran, "BOŞLUK: duraklat   ESC: bitir", (10, ekran.shape[0] - 30), boyut=14)
                cv2.imshow("Veri toplama (yüzler kayıtta bulanık)", ekran)
                tus = cv2.waitKey(1) & 0xFF
                if tus == ESC_TUSU:
                    break
                if tus == BOSLUK_TUSU:
                    duraklatildi = not duraklatildi
    finally:
        kaynak.release()
        if bulaniklastirici:
            bulaniklastirici.kapat()
        if not args.gosterme:
            cv2.destroyAllWindows()

    toplam = len(list(hedef.glob("*.jpg")))
    print(f"[özet] Bu oturumda kaydedilen: {kaydedilen}  |  '{args.sinif}' klasöründeki toplam kare: {toplam}")
    print("[sonraki adım] Kareleri Roboflow'a yükleyip etiketleyin: egitim_colab.md -> 'Kendi veri setiniz'")


if __name__ == "__main__":
    main()
