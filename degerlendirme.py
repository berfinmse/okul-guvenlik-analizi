"""
degerlendirme.py - Test videoları üzerinde sistemi değerlendirir.

Etiketler dosya adının önekinden okunur:
    nesneli_   -> görünür (oyuncak/maket) nesne var  -> alarm BEKLENİR
    nesnesiz_  -> nesne yok                          -> alarm beklenmez
    telefon_   -> elde telefon (zor negatif)         -> alarm beklenmez
    cep_       -> eller cepte (poz için zor negatif) -> alarm beklenmez

Bir dosyada en az MIN_UYARI_KARE kare uyarı alırsa o dosya "alarm verdi" sayılır.
Sonuçlar ornek_ciktilar/ içine tablo (CSV + Markdown) ve grafik (PNG) olarak kaydedilir.

Kullanım:
    python degerlendirme.py                         # test_videolari/ klasörü
    python degerlendirme.py --klasor baska_klasor --model modeller/best.pt
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt

from main import AnalizAyarlari, AnalizOturumu
from ortak import CIKTI_KLASORU, GORSEL_UZANTILARI, VIDEO_UZANTILARI, kareleri_isle, kaynak_fps

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
VARSAYILAN_KLASOR = "test_videolari"
MIN_UYARI_KARE = 3   # Tek karelik titremeleri alarm saymamak için

# önek -> (kategori adı, alarm bekleniyor mu)
ETIKETLER = {
    "nesneli_": ("nesneli", True),
    "nesnesiz_": ("nesnesiz", False),
    "telefon_": ("telefon", False),
    "cep_": ("cep", False),
}

SONUC_ADLARI = {
    (True, True): "Doğru alarm",
    (False, True): "Yanlış alarm",
    (True, False): "Kaçırılan",
    (False, False): "Doğru sessizlik",
}

GRAFIK_RENGI = "#257de0"
METIN_RENGI = "#191919"
IKINCIL_METIN = "#666666"


def etiket_bul(dosya: Path) -> tuple[str, bool] | None:
    """Dosya adının önekinden (kategori, beklenen) döndürür; bilinmiyorsa None."""
    ad = dosya.name.lower()
    for onek, etiket in ETIKETLER.items():
        if ad.startswith(onek):
            return etiket
    return None


def dosyayi_degerlendir(dosya: Path, ayarlar: AnalizAyarlari) -> dict:
    """Tek dosyayı baştan sona işler, uyarı sayılarını döndürür."""
    ayarlar = replace(ayarlar, zamansal_teyit=dosya.suffix.lower() not in GORSEL_UZANTILARI)
    oturum = AnalizOturumu(ayarlar, kaynak_adi=dosya.stem, uyari_kaydet=False, fps=kaynak_fps(str(dosya)))
    try:
        kareleri_isle(str(dosya), lambda kare: oturum.isle(kare).kare, goster=False)
    finally:
        oturum.kapat()
    return oturum.ozet()


def oran(pay: int, payda: int) -> float | None:
    return pay / payda if payda else None


def bicimle(deger: float | None) -> str:
    return "tanımsız" if deger is None else f"{deger:.2f}"


def tablolari_kaydet(satirlar: list[dict], metrikler: dict) -> tuple[Path, Path]:
    """Sonuçları CSV ve Markdown tablosu olarak kaydeder."""
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
    csv_yolu = CIKTI_KLASORU / "degerlendirme_sonuclari.csv"
    md_yolu = CIKTI_KLASORU / "degerlendirme_tablosu.md"
    alanlar = ["dosya", "kategori", "beklenen", "tahmin", "sonuc",
               "toplam_kare", "uyari_kare", "nesne_kare", "poz_kare"]

    # utf-8-sig: Excel'de Türkçe karakterler doğru görünsün
    with open(csv_yolu, "w", newline="", encoding="utf-8-sig") as f:
        yazici = csv.DictWriter(f, fieldnames=alanlar)
        yazici.writeheader()
        yazici.writerows(satirlar)

    satir_metinleri = [
        f"| {s['dosya']} | {s['kategori']} | {'alarm' if s['beklenen'] else '-'} | "
        f"{'alarm' if s['tahmin'] else '-'} | {s['sonuc']} | {s['uyari_kare']}/{s['toplam_kare']} | "
        f"{s['nesne_kare']} | {s['poz_kare']} |"
        for s in satirlar
    ]
    md = "\n".join([
        "# Değerlendirme Sonuçları",
        "",
        "> Bu sistem karar vermez, yalnızca insan kontrolüne yönlendiren risk işareti üretir.",
        "",
        "| Dosya | Kategori | Beklenen | Tahmin | Sonuç | Uyarı karesi | Nesne | Poz |",
        "|-------|----------|----------|--------|-------|--------------|-------|-----|",
        *satir_metinleri,
        "",
        "| Doğru alarm | Yanlış alarm | Kaçırılan | Doğru sessizlik | Precision | Recall |",
        "|-------------|--------------|-----------|-----------------|-----------|--------|",
        f"| {metrikler['dogru_alarm']} | {metrikler['yanlis_alarm']} | {metrikler['kacirilan']} | "
        f"{metrikler['dogru_sessizlik']} | {bicimle(metrikler['precision'])} | {bicimle(metrikler['recall'])} |",
        "",
        f"Bir dosya, en az {MIN_UYARI_KARE} karede uyarı oluştuysa \"alarm verdi\" sayılmıştır.",
        "",
    ])
    md_yolu.write_text(md, encoding="utf-8")
    return csv_yolu, md_yolu


def grafik_kaydet(satirlar: list[dict], metrikler: dict) -> Path:
    """Sonuç sayıları ve kategori bazında alarm oranı grafiğini kaydeder."""
    yol = CIKTI_KLASORU / "degerlendirme_grafik.png"
    fig, (sol, sag) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120)

    def eksen_sadelestir(ax) -> None:
        for kenar in ("top", "right", "left"):
            ax.spines[kenar].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors=IKINCIL_METIN, length=0)
        ax.yaxis.grid(True, color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)

    # 1) Sonuç sayıları
    adlar = ["Doğru alarm", "Yanlış alarm", "Kaçırılan", "Doğru sessizlik"]
    degerler = [metrikler["dogru_alarm"], metrikler["yanlis_alarm"],
                metrikler["kacirilan"], metrikler["dogru_sessizlik"]]
    cubuklar = sol.bar(adlar, degerler, color=GRAFIK_RENGI, width=0.55)
    sol.bar_label(cubuklar, color=METIN_RENGI, padding=3)
    sol.set_title(f"Dosya bazında sonuçlar\nPrecision: {bicimle(metrikler['precision'])}   "
                  f"Recall: {bicimle(metrikler['recall'])}", color=METIN_RENGI, fontsize=11)
    sol.set_ylabel("Dosya sayısı", color=IKINCIL_METIN)
    sol.set_ylim(0, max(degerler + [1]) * 1.2)
    eksen_sadelestir(sol)

    # 2) Kategori bazında alarm oranı
    kategoriler = [k for k, _ in ETIKETLER.values()]
    oranlar, etiketler = [], []
    for kategori in kategoriler:
        grup = [s for s in satirlar if s["kategori"] == kategori]
        alarm = sum(s["tahmin"] for s in grup)
        oranlar.append(alarm / len(grup) * 100 if grup else 0)
        etiketler.append(f"{alarm}/{len(grup)}" if grup else "veri yok")
    cubuklar = sag.bar(kategoriler, oranlar, color=GRAFIK_RENGI, width=0.55)
    sag.bar_label(cubuklar, labels=etiketler, color=METIN_RENGI, padding=3)
    sag.set_title("Kategoriye göre alarm oranı\n(yalnızca 'nesneli' kategorisinde beklenir)",
                  color=METIN_RENGI, fontsize=11)
    sag.set_ylabel("Alarm veren dosya (%)", color=IKINCIL_METIN)
    sag.set_ylim(0, 115)
    eksen_sadelestir(sag)

    fig.text(0.5, 0.005, "Bu sistem karar vermez, yalnızca insan kontrolüne yönlendiren risk işareti üretir.",
             ha="center", fontsize=8, color=IKINCIL_METIN)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(yol)
    plt.close(fig)
    return yol


def arguman_ayristir() -> argparse.Namespace:
    a = argparse.ArgumentParser(description="Test videoları üzerinde değerlendirme.")
    a.add_argument("--klasor", default=VARSAYILAN_KLASOR, help="Test dosyalarının klasörü")
    a.add_argument("--model", default=None, help="'dunya' (YOLO-World) ya da eğitilmiş YOLO modeli yolu")
    a.add_argument("--guven", type=float, default=None, help="Nesne güven eşiği (varsayılan: modele göre)")
    return a.parse_args()


def main() -> None:
    args = arguman_ayristir()
    klasor = Path(args.klasor)
    if not klasor.is_dir():
        raise SystemExit(f"Klasör bulunamadı: {klasor}  (README'deki 'Değerlendirme' bölümüne bakın)")

    uzantilar = GORSEL_UZANTILARI | VIDEO_UZANTILARI
    dosyalar = sorted(d for d in klasor.iterdir() if d.suffix.lower() in uzantilar)
    ayarlar = AnalizAyarlari(nesne_guven=args.guven, model_yolu=args.model)

    satirlar = []
    for dosya in dosyalar:
        etiket = etiket_bul(dosya)
        if etiket is None:
            print(f"[atlandı] Bilinmeyen önek: {dosya.name}")
            continue
        kategori, beklenen = etiket
        print(f"[işleniyor] {dosya.name}")
        ozet = dosyayi_degerlendir(dosya, ayarlar)
        tahmin = ozet["uyari_kare"] >= MIN_UYARI_KARE
        satirlar.append({
            "dosya": dosya.name, "kategori": kategori, "beklenen": beklenen, "tahmin": tahmin,
            "sonuc": SONUC_ADLARI[(beklenen, tahmin)],
            "toplam_kare": ozet["toplam_kare"], "uyari_kare": ozet["uyari_kare"],
            "nesne_kare": ozet["nesne_kare"], "poz_kare": ozet["poz_kare"],
        })

    if not satirlar:
        raise SystemExit("Değerlendirilecek etiketli dosya bulunamadı.")

    sayac = {ad: sum(s["sonuc"] == ad for s in satirlar) for ad in SONUC_ADLARI.values()}
    metrikler = {
        "dogru_alarm": sayac["Doğru alarm"],
        "yanlis_alarm": sayac["Yanlış alarm"],
        "kacirilan": sayac["Kaçırılan"],
        "dogru_sessizlik": sayac["Doğru sessizlik"],
    }
    metrikler["precision"] = oran(metrikler["dogru_alarm"], metrikler["dogru_alarm"] + metrikler["yanlis_alarm"])
    metrikler["recall"] = oran(metrikler["dogru_alarm"], metrikler["dogru_alarm"] + metrikler["kacirilan"])

    csv_yolu, md_yolu = tablolari_kaydet(satirlar, metrikler)
    grafik_yolu = grafik_kaydet(satirlar, metrikler)

    print("\n========== DEĞERLENDİRME ==========")
    print(f"Doğru alarm: {metrikler['dogru_alarm']}  Yanlış alarm: {metrikler['yanlis_alarm']}  "
          f"Kaçırılan: {metrikler['kacirilan']}  Doğru sessizlik: {metrikler['dogru_sessizlik']}")
    print(f"Precision: {bicimle(metrikler['precision'])}  Recall: {bicimle(metrikler['recall'])}")
    print(f"Kaydedildi: {csv_yolu.name}, {md_yolu.name}, {grafik_yolu.name} -> {CIKTI_KLASORU}")


if __name__ == "__main__":
    main()
