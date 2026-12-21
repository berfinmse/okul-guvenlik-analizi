"""
arayuz.py - Streamlit web arayüzü.

Çalıştırma:
    streamlit run arayuz.py

Dört sekme vardır:
  * Canlı kamera: bilgisayarın kamerası açılır, her kare anında analiz edilir.
  * Dosya analizi: video veya fotoğraf yüklenir ve baştan sona işlenir.
  * Kayıtlar: kaydedilen uyarı kareleri tarih ve saatle listelenir.
  * Ayarlar: tek bir hassasiyet seçimi; ayrıntılı eşikler "Gelişmiş ayarlar" altındadır.
    Seçimler arayuz_ayarlari.json dosyasında saklanır ve sonraki açılışta hatırlanır.

İşleme mantığı main.py'deki AnalizOturumu / kare_isle ile ortaktır; burada yalnızca
arayüz kodu bulunur.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import wave
import zipfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from main import (UYARI_KAYIT_ARALIGI, UYARI_KAYIT_DOSYASI, UYARI_KLASORU, UYARI_METNI, AnalizAyarlari,
                  AnalizOturumu, KareSonucu, kayitlari_oku)
from nesne_tespiti import DUNYA_ANAHTARI, DUNYA_GUVEN_ESIGI, NESNE_GUVEN_ESIGI
from ortak import GORSEL_UZANTILARI, VIDEO_UZANTILARI, CanliKamera
from pose_analizi import ANI_HAREKET_ESIGI, ARDISIK_SANIYE, BEL_YAKINLIK_ESIGI, SABITLIK_ESIGI, SALINIM_ESIGI, PozEsikleri

# ---------------------------------------------------------------------------
# Arayüz ayarları
# ---------------------------------------------------------------------------
GOSTERIM_ARALIGI = 2          # Video dosyasında hız için her N karede bir ekran güncellenir
METRIK_ARALIGI = 10           # Canlı modda özet kartları her N karede bir güncellenir
CANLI_EN_UZUN_SANIYE = 600    # Canlı mod en fazla bu kadar sürer (unutulan kamera kapanır)
GUVEN_ALT_SINIRI = 0.05     # Nesne güven eşiği kaydırıcısının en düşük değeri
GALERI_EN_FAZLA = 24          # Galeride gösterilecek en fazla uyarı karesi
GALERI_SUTUN = 4
KUCUK_RESIM_GENISLIGI = 320   # Galeri küçük resim genişliği (piksel)
KAYIT_GALERI_EN_FAZLA = 12    # "Kaydedilen uyarılar" bölümünde gösterilecek en fazla görsel
SESLI_UYARI_ISARETLERI = ("nesne", "hareket")   # Canlı kamerada hepsi aynı anda varsa ses çalar
SESLI_UYARI_ARALIGI = 4.0     # İşaretler sürerken ses en sık bu kadar saniyede bir tekrarlanır
SES_ORNEKLEME = 22050         # Uyarı sesinin örnekleme hızı (Hz)
SES_NOTALARI = ((880, 0.18), (1175, 0.18), (880, 0.18), (1175, 0.30))   # (frekans Hz, süre sn)
KALICI_NOT = "Sistem kesin karar vermez. Yalnızca bir insanı uyaran risk işareti üretir."
OYUNCAK_NOTU = "Test için yalnızca oyuncak, plastik veya maket nesneler kullanın."
TUM_GUNLER, TUM_ISARETLER = "Tüm günler", "Tüm işaretler"

COZUNURLUK_SECENEKLERI = {          # YOLO girdi boyutu: büyüdükçe uzak nesneler seçilir ama yavaşlar
    "Normal (640, hızlı)": 640,
    "Yüksek (960)": 960,
    "Çok yüksek (1280, yavaş)": 1280,
}
POZ_IPUCU = ("Kol duruşu analizi için kameradan 2-3 m uzaklaşın (kalçalar görünmeli). "
             "Ani kol hareketi yakın mesafede de izlenir; omuzlar görünmeli.")

MODEL_SECENEKLERI = {
    "YOLO-World (silah benzeri nesneler dahil, eğitimsiz)": DUNYA_ANAHTARI,
    "COCO (yalnızca bıçak ve makas)": None,
    "Eğitilmiş model (egitim_colab.md)": "ozel",
}

# ---------------------------------------------------------------------------
# Hassasiyet seçenekleri ve saklanan ayarlar
# ---------------------------------------------------------------------------
# "Dengeli" modüllerdeki varsayılan eşiklerdir. Yalnızca etkisi kolay anlaşılan eşikler değişir;
# bele yakınlık, sabit kol ve normal salınım her seçenekte aynı kalır.
HASSASIYETLER = {
    "Düşük": {"guven_dunya": 0.25, "guven_diger": 0.50, "ani": 2.5, "ardisik": 1.2},
    "Dengeli": {"guven_dunya": DUNYA_GUVEN_ESIGI, "guven_diger": NESNE_GUVEN_ESIGI,
                "ani": ANI_HAREKET_ESIGI, "ardisik": ARDISIK_SANIYE},
    "Yüksek": {"guven_dunya": 0.10, "guven_diger": 0.25, "ani": 1.5, "ardisik": 0.6},
}
HASSASIYET_ACIKLAMALARI = {
    "Düşük": "Daha az uyarı çıkar, bazı durumlar kaçabilir.",
    "Dengeli": "Önerilen başlangıç.",
    "Yüksek": "Daha çok uyarı çıkar, yanlış alarm da artar.",
}

AYAR_DOSYASI = Path(__file__).resolve().parent / "arayuz_ayarlari.json"
VARSAYILAN_AYARLAR = {
    "hassasiyet": "Dengeli",
    "nesne": True, "poz": True, "kaydet": True, "ses": True,
    "model": next(iter(MODEL_SECENEKLERI)), "ozel_model": "modeller/best.pt",
    "elle": False,                       # True: aşağıdaki eşikler hassasiyet seçiminin yerine geçer
    "guven_dunya": DUNYA_GUVEN_ESIGI, "guven_diger": NESNE_GUVEN_ESIGI,
    "bel": BEL_YAKINLIK_ESIGI, "sabitlik": SABITLIK_ESIGI, "salinim": SALINIM_ESIGI,
    "ani": ANI_HAREKET_ESIGI, "ardisik": ARDISIK_SANIYE,
    "cozunurluk": next(iter(COZUNURLUK_SECENEKLERI)),
    "aralik_canli": 2, "aralik_dosya": 1,
    "parcali_canli": False, "parcali_dosya": True,
    "kamera": 0,
}
ARALIKLAR = {                            # (en az, en çok, adım): kaydırıcılar ve dosya doğrulaması
    "guven_dunya": (GUVEN_ALT_SINIRI, 0.95, 0.05), "guven_diger": (GUVEN_ALT_SINIRI, 0.95, 0.05),
    "bel": (0.10, 0.80, 0.05), "sabitlik": (0.01, 0.15, 0.01), "salinim": (0.03, 0.30, 0.01),
    "ani": (1.0, 6.0, 0.25), "ardisik": (0.3, 3.0, 0.1),
    "aralik_canli": (1, 5, 1), "aralik_dosya": (1, 5, 1), "kamera": (0, 9, 1),
}
SECENEKLER = {"hassasiyet": list(HASSASIYETLER), "model": list(MODEL_SECENEKLERI),
              "cozunurluk": list(COZUNURLUK_SECENEKLERI)}


def ayarlari_oku() -> dict:
    """Saklanan ayarları okur; eksik, bozuk veya aralık dışı değerlerin yerine varsayılanı koyar."""
    ayarlar = dict(VARSAYILAN_AYARLAR)
    try:
        kayitli = json.loads(AYAR_DOSYASI.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ayarlar
    if not isinstance(kayitli, dict):
        return ayarlar
    for ad, varsayilan in VARSAYILAN_AYARLAR.items():
        deger = kayitli.get(ad)
        if ad in ARALIKLAR:
            en_az, en_cok, _ = ARALIKLAR[ad]
            if isinstance(deger, (int, float)) and not isinstance(deger, bool) and en_az <= deger <= en_cok:
                ayarlar[ad] = type(varsayilan)(deger)
        elif type(deger) is type(varsayilan) and deger in SECENEKLER.get(ad, [deger]):
            ayarlar[ad] = deger
    return ayarlar


def ayarlari_yaz(ayarlar: dict) -> None:
    """Ayarları saklar. Yazılamazsa arayüz çalışmaya devam eder, yalnızca hatırlamaz."""
    try:
        AYAR_DOSYASI.write_text(json.dumps(ayarlar, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def gecerli_esikler(a: dict) -> dict:
    """Kullanılacak eşikler: elle ayar açıksa kaydırıcılar, değilse hassasiyet seçimi."""
    esikler = {ad: a[ad] if a["elle"] else VARSAYILAN_AYARLAR[ad]
               for ad in ("guven_dunya", "guven_diger", "bel", "sabitlik", "salinim", "ani", "ardisik")}
    if not a["elle"]:
        esikler.update(HASSASIYETLER[a["hassasiyet"]])
    return esikler


def analiz_ayarlari(a: dict, yuz: bool, canli: bool) -> AnalizAyarlari:
    """Arayüz seçimlerini modüllerin beklediği ayarlara çevirir."""
    e = gecerli_esikler(a)
    model_yolu = MODEL_SECENEKLERI[a["model"]]
    if model_yolu == "ozel":
        model_yolu = a["ozel_model"].strip() or None
    return AnalizAyarlari(
        yuz=yuz, nesne=a["nesne"], poz=a["poz"],
        nesne_guven=e["guven_dunya"] if model_yolu == DUNYA_ANAHTARI else e["guven_diger"],
        model_yolu=model_yolu,
        poz_esikleri=PozEsikleri(bel_yakinlik=e["bel"], sabitlik=e["sabitlik"], salinim=e["salinim"],
                                 ardisik_saniye=e["ardisik"], ani_hareket=e["ani"]),
        nesne_goruntu_boyutu=COZUNURLUK_SECENEKLERI[a["cozunurluk"]],
        nesne_tarama_araligi=a["aralik_canli" if canli else "aralik_dosya"],
        yuz_parcali_tarama=a["parcali_canli" if canli else "parcali_dosya"],
    )


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def kucuk_resim(kare: np.ndarray) -> np.ndarray:
    """Galeri için küçültülmüş RGB kopya üretir."""
    yukseklik, genislik = kare.shape[:2]
    oran = KUCUK_RESIM_GENISLIGI / genislik
    kucuk = cv2.resize(kare, (KUCUK_RESIM_GENISLIGI, int(yukseklik * oran)))
    return cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB)


def rgb(kare: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)


class Galeri:
    """Uyarı karelerini toplar: uyarının başladığı kare ve uyarı sürerken arada bir kare."""

    def __init__(self) -> None:
        self.ogeler: list[tuple[np.ndarray, str]] = []
        self._onceki_uyari = False

    def guncelle(self, sonuc: KareSonucu, kare_no: int) -> None:
        yeni = sonuc.uyari and (not self._onceki_uyari or kare_no % UYARI_KAYIT_ARALIGI == 0)
        if yeni and len(self.ogeler) < GALERI_EN_FAZLA:
            self.ogeler.append((kucuk_resim(sonuc.kare), f"Kare {kare_no} · {datetime.now():%H:%M:%S}"))
        self._onceki_uyari = sonuc.uyari


def uyari_sesi(sira: int = 0) -> bytes:
    """Kısa, iki tonlu uyarı sesini WAV olarak üretir (ses dosyası indirmeye gerek kalmaz).

    Streamlit aynı sesi ikinci kez kendiliğinden çalmaz. Bu yüzden sona `sira` kadar sessiz
    örnek eklenir: kulakla fark edilmez ama her uyarı ayrı bir ses sayılır.
    """
    parcalar = []
    for frekans, sure in SES_NOTALARI:
        t = np.arange(int(SES_ORNEKLEME * sure)) / SES_ORNEKLEME
        zarf = np.minimum(1.0, np.minimum(t, sure - t) / 0.01)   # Nota başı ve sonunda çıtırtı olmasın
        parcalar.append(0.6 * zarf * np.sin(2 * np.pi * frekans * t))
    parcalar.append(np.zeros(sira))
    veri = (np.concatenate(parcalar) * 32767).astype("<i2")
    tampon = io.BytesIO()
    with wave.open(tampon, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SES_ORNEKLEME)
        w.writeframes(veri.tobytes())
    return tampon.getvalue()


class SesliUyari:
    """Nesne ve ani kol hareketi işaretleri aynı anda varsa sesin ne zaman çalacağına karar verir."""

    def __init__(self) -> None:
        self.sayi = 0
        self._son_zaman: float | None = None

    def guncelle(self, kaynaklar: list[str], zaman: float) -> bool:
        if not all(isaret in kaynaklar for isaret in SESLI_UYARI_ISARETLERI):
            return False
        if self._son_zaman is not None and zaman - self._son_zaman < SESLI_UYARI_ARALIGI:
            return False
        self._son_zaman = zaman
        self.sayi += 1
        return True


def gizli_ses_alani(anahtar: str):
    """Oynatma çubuğu görünmeyen bir ses alanı açar; ses tarayıcıda çalar."""
    st.html(f"<style>.st-key-{anahtar} {{display: none;}}</style>")
    return st.container(key=anahtar).empty()


# ---------------------------------------------------------------------------
# Ayarlar sekmesi
# ---------------------------------------------------------------------------
def denetim(tur, ad: str, etiket: str, **ek):
    """Değeri hatırlanan bir Streamlit denetimi çizer (tur: st.checkbox, st.slider ...).

    Streamlit ekranda olmayan denetimlerin değerini unutur. Bu yüzden asıl değer
    session_state.a sözlüğünde tutulur ve denetim yeniden çizilirken oradan yüklenir.
    """
    a = st.session_state.a
    st.session_state.setdefault(f"d_{ad}", a[ad])
    if ad in ARALIKLAR:
        ek["min_value"], ek["max_value"], ek["step"] = ARALIKLAR[ad]
    if ad in SECENEKLER:
        ek["options"] = SECENEKLER[ad]
    a[ad] = tur(etiket, key=f"d_{ad}", **ek)
    return a[ad]


def varsayilanlara_don() -> None:
    """Bütün ayarları varsayılana çevirir (düğme geri çağrısı)."""
    st.session_state.a = dict(VARSAYILAN_AYARLAR)
    for ad in VARSAYILAN_AYARLAR:
        st.session_state.pop(f"d_{ad}", None)
    st.session_state.yuz = True


def elle_ayara_gec() -> None:
    """Elle ayar açılınca kaydırıcılar, o an kullanılan hassasiyetin değerlerinden başlar."""
    if st.session_state.d_elle:
        a = st.session_state.a
        for ad, deger in gecerli_esikler({**a, "elle": False}).items():
            a[ad] = deger
            st.session_state.pop(f"d_{ad}", None)


def ayarlar_sekmesi() -> dict:
    """Ayarlar sekmesini çizer; yüz seçimini ve modelin hazır olup olmadığını döndürür."""
    a = st.session_state.a
    st.caption("Kamerayı yerine koyunca bir kez ayarlamanız yeterlidir; seçimleriniz hatırlanır. "
               "Kamera açıkken bir ayarı değiştirirseniz kamera durur, yeniden başlatmanız gerekir.")

    denetim(st.radio, "hassasiyet", "Hassasiyet", horizontal=True, disabled=a["elle"],
            captions=[HASSASIYET_ACIKLAMALARI[h] for h in HASSASIYETLER])
    if a["elle"]:
        st.info("Eşikler elle ayarlanıyor, bu yüzden hassasiyet seçimi kullanılmıyor. Geri dönmek için "
                "Gelişmiş ayarlar'da *Eşikleri elle ayarla* kutusunun işaretini kaldırın.")

    sol, sag = st.columns(2)
    with sol:
        st.markdown("**Çalışan modüller**")
        # Gizlilik: yüz bulanıklaştırmanın kapatıldığı hatırlanmaz, her açılışta açık başlar
        st.session_state.setdefault("yuz", True)
        yuz = st.checkbox("Yüz bulanıklaştır", key="yuz",
                          help="Gizlilik için sayfa her açıldığında açık başlar.")
        denetim(st.checkbox, "nesne", "Nesne tespiti",
                help="Silah benzeri nesne, kesici alet ve makas aynı uyarıyı tetikler. Ekrandaki tür "
                     "etiketi yalnızca görevliye bilgi verir.")
        denetim(st.checkbox, "poz", "Poz analizi (deneysel)", help=POZ_IPUCU)
    with sag:
        st.markdown("**Kayıt**")
        denetim(st.checkbox, "kaydet", "Uyarı karelerini tarih ve saatle kaydet",
                help="Kapalıyken uyarı kareleri yalnızca bu oturumda ekranda gösterilir.")
        st.caption(f"Klasör: `{UYARI_KLASORU}`")
        st.markdown("**Ses**")
        denetim(st.checkbox, "ses", "Canlı kamerada sesli uyarı",
                help="Nesne ve ani kol hareketi işaretleri aynı anda oluşunca çalar. Nesne tespiti ve "
                     "poz analizi açık olmalıdır.")
        if st.button("Sesi dene", disabled=st.session_state.canli):
            st.session_state.ses_deneme = st.session_state.get("ses_deneme", 0) + 1
            gizli_ses_alani("ses_deneme_alani").audio(uyari_sesi(st.session_state.ses_deneme), autoplay=True)

    with st.expander("Gelişmiş ayarlar"):
        model_hazir = gelismis_ayarlar(a)

    st.button("Varsayılanlara dön", on_click=varsayilanlara_don)
    return {"yuz": yuz, "model_hazir": model_hazir}


def gelismis_ayarlar(a: dict) -> bool:
    """Model, eşik ve hız ayarları. Seçilen model kullanılabilir değilse False döndürür."""
    model_hazir = True
    denetim(st.selectbox, "model", "Nesne modeli", disabled=not a["nesne"])
    model_yolu = MODEL_SECENEKLERI[a["model"]]
    dunya = model_yolu == DUNYA_ANAHTARI
    if model_yolu == "ozel":
        yol = denetim(st.text_input, "ozel_model", "Model yolu").strip()
        if a["nesne"] and not (yol and Path(yol).is_file()):
            model_hazir = False
            st.error("Model dosyası bulunamadı. Önce egitim_colab.md ile modeli eğitip best.pt dosyasını "
                     "modeller/ klasörüne koyun ya da YOLO-World'ü seçin.")
    elif dunya:
        st.caption("Eğitim gerektirmeden 'gun', 'toy gun', 'knife' gibi kelimelerle arar. İlk açılışta "
                   "birkaç dakika hazırlanır. Fotoğraflarda otomatik olarak daha isabetli büyük model "
                   "kullanılır (fotoğraf başına birkaç saniye; ilk kullanımda ~140 MB iner).")
    else:
        st.caption("COCO modelinde silah sınıfı yoktur; oyuncak silah tanınmaz.")

    st.divider()
    denetim(st.checkbox, "elle", "Eşikleri elle ayarla", on_change=elle_ayara_gec)
    guven = "guven_dunya" if dunya else "guven_diger"
    if a["elle"]:
        sol, sag = st.columns(2)
        with sol:
            denetim(st.slider, guven, "Nesne güven eşiği", disabled=not a["nesne"],
                    help="Boş yere nesne uyarısı çıkıyorsa artırın, oyuncağı görmüyorsa azaltın.")
            denetim(st.slider, "ani", "Ani kol hareketi eşiği (gövde boyu/sn)", disabled=not a["poz"],
                    help="Normal yürürken uyarı çıkıyorsa artırın. Görüntüdeki 'bilek hızı' değeri yol gösterir.")
            denetim(st.slider, "ardisik", "Kol duruşu için kesintisiz süre (sn)", disabled=not a["poz"],
                    help="Artırırsanız uyarı azalır.")
        with sag:
            denetim(st.slider, "bel", "Bele yakınlık eşiği (gövde boyuna oran)", disabled=not a["poz"],
                    help="El bele ne kadar yakın olmalı? Artırırsanız uyarı artar.")
            denetim(st.slider, "sabitlik", "Sabit kol eşiği (salınım)", disabled=not a["poz"],
                    help="Kol ne kadar kıpırdarsa hâlâ sabit sayılır? Artırırsanız uyarı artar.")
            denetim(st.slider, "salinim", "Normal salınım eşiği", disabled=not a["poz"],
                    help="Diğer kol en az ne kadar sallanmalı? Artırırsanız uyarı azalır.")
    else:
        e = gecerli_esikler(a)
        st.caption(f"Şu an **{a['hassasiyet']}** seçili: nesne güven eşiği %{e[guven] * 100:.0f}, ani kol "
                   f"hareketi {e['ani']:g} gövde boyu/sn, kol duruşu süresi {e['ardisik']:g} sn.")

    st.divider()
    denetim(st.selectbox, "cozunurluk", "Uzak nesneler için çözünürlük", disabled=not a["nesne"],
            help="Uzaktaki küçük nesneler için yükseltin. Her adım taramayı ~2 kat yavaşlatır.")
    sol, sag = st.columns(2)
    for sutun, tur, baslik in ((sol, "canli", "Canlı kamera"), (sag, "dosya", "Dosya analizi")):
        with sutun:
            st.markdown(f"**{baslik}**")
            denetim(st.slider, f"aralik_{tur}", "Nesne taraması her N karede bir", disabled=not a["nesne"],
                    help="2-3 görüntüyü akıcı yapar; uyarı tutma sayesinde nesne kaybolmaz.")
            denetim(st.checkbox, f"parcali_{tur}", "Uzaktaki yüzler için ayrıntılı tarama (yavaş)")
    return model_hazir


def oturum_olustur(ayarlar: AnalizAyarlari, kaynak_adi: str, kaydet: bool) -> AnalizOturumu:
    """Modelleri yükler (YOLO-World ilk seferde uzun sürebilir)."""
    with st.spinner("Modeller yükleniyor..."):
        return AnalizOturumu(ayarlar, kaynak_adi=kaynak_adi, uyari_kaydet=kaydet)


# ---------------------------------------------------------------------------
# Canlı webcam
# ---------------------------------------------------------------------------
def webcam_analiz(kamera_indeksi: int, ayarlar: AnalizAyarlari, kaydet: bool, sesli: bool = True) -> bool:
    """Kamerayı açar ve 'Durdur'a basılana kadar her kareyi analiz eder.

    Streamlit, 'Durdur' düğmesine basılınca çalışan döngüyü keser. Bu yüzden sonuçlar
    döngü boyunca her karede session_state'e yazılır; sonraki çalıştırmada özet bu
    kayıttan gösterilir. finally bloğu kamerayı kapatır. Süre sınırına ulaşıldıysa True döner.
    """
    oturum = oturum_olustur(ayarlar, "webcam", kaydet)
    kamera = CanliKamera(kamera_indeksi)   # Her zaman en yeni kare: görüntü geriden gelmez
    galeri = Galeri()
    # Galeri listesi aynı nesne olarak paylaşılır; özet her karede güncellenir
    st.session_state.sonuc_canli = [oturum.ozet(), galeri.ogeler, ayarlar, None]
    try:
        if not kamera.isOpened():
            st.error(f"Kamera açılamadı (numara {kamera_indeksi}). Başka bir uygulama kamerayı "
                     "kullanıyor olabilir ya da işletim sistemi kamera iznini vermemiş olabilir.")
            return False

        durum_alani = st.empty()
        sol, sag = st.columns([4, 1])
        goruntu_alani = sol.empty()
        metrikler = [sag.empty() for _ in range(4)]
        ses_alani = gizli_ses_alani("ses_canli")
        sesli_uyari = SesliUyari()
        baslangic = time.time()

        while time.time() - baslangic < CANLI_EN_UZUN_SANIYE:
            okundu, kare = kamera.read()
            if not okundu:
                st.warning("Kameradan görüntü alınamadı.")
                break
            kare = cv2.flip(kare, 1)  # Ayna görüntüsü: kullanıcı kendini doğal görür
            sonuc = oturum.isle(kare)
            galeri.guncelle(sonuc, oturum.toplam_kare)
            st.session_state.sonuc_canli[0] = oturum.ozet()

            if sesli and sesli_uyari.guncelle(sonuc.kaynaklar, time.time()):
                ses_alani.audio(uyari_sesi(sesli_uyari.sayi), autoplay=True)

            if sonuc.uyari:
                durum_alani.error(f"**{UYARI_METNI}**: bir görevlinin bakması için risk işareti oluştu.")
            elif sonuc.poz is not None and sonuc.poz.durum in ("atlandi", "kisi_yok"):
                durum_alani.info(f"Risk işareti yok. {POZ_IPUCU}")
            else:
                durum_alani.info("Risk işareti yok. Analiz sürüyor; bitirmek için **Durdur**'a basın.")
            goruntu_alani.image(rgb(sonuc.kare), width="stretch")

            if oturum.toplam_kare % METRIK_ARALIGI == 0:
                ozet = oturum.ozet()
                gecen = time.time() - baslangic
                metrikler[0].metric("Toplam kare", ozet["toplam_kare"])
                metrikler[1].metric("Nesne uyarısı (kare)", ozet["nesne_kare"])
                metrikler[2].metric("Poz uyarısı (kare)", ozet["poz_kare"])
                metrikler[3].metric("Hız (kare/sn)", f"{ozet['toplam_kare'] / max(gecen, 1e-6):.1f}")
        else:
            return True
        return False
    finally:
        kamera.release()
        oturum.kapat()
        st.session_state.sonuc_canli[0] = oturum.ozet()
        st.session_state.canli = False


# ---------------------------------------------------------------------------
# Dosya
# ---------------------------------------------------------------------------
def dosya_analiz(dosya, ayarlar: AnalizAyarlari, kaydet: bool) -> None:
    """Yüklenen dosyayı işler ve sonucu session_state'e yazar."""
    uzanti = Path(dosya.name).suffix.lower()
    # Tek fotoğrafta zaman bilgisi yoktur; nesne için zamansal teyit kapatılır
    ayarlar = replace(ayarlar, zamansal_teyit=uzanti not in GORSEL_UZANTILARI)
    oturum = oturum_olustur(ayarlar, Path(dosya.name).stem, kaydet)
    galeri = Galeri()
    goruntu_alani = st.empty()
    ilerleme = st.progress(0.0, text="Hazırlanıyor...")
    adaylar = None   # Fotoğrafta risk işareti çıkmazsa: modelin eşik altında gördükleri

    try:
        if uzanti in GORSEL_UZANTILARI:
            kare = cv2.imdecode(np.frombuffer(dosya.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if kare is None:
                st.error("Görsel okunamadı.")
                return
            temiz = kare.copy()   # Tanılama için bulanıksız kopya (yalnızca bellekte)
            sonuc = oturum.isle(kare)
            galeri.guncelle(sonuc, oturum.toplam_kare)
            if ayarlar.nesne and "nesne" not in sonuc.kaynaklar:
                adaylar = oturum.moduller.nesne.dedektor.adaylar(temiz)
            goruntu_alani.image(rgb(sonuc.kare), width="stretch")
            ilerleme.progress(1.0, text="Tamamlandı")
            return

        # Video: OpenCV dosya yolu istediği için geçici dosyaya yazılır, sonunda silinir
        with tempfile.NamedTemporaryFile(suffix=uzanti, delete=False) as gecici:
            gecici.write(dosya.getvalue())
            gecici_yol = gecici.name
        kaynak = cv2.VideoCapture(gecici_yol)
        oturum.fps = kaynak.get(cv2.CAP_PROP_FPS) or 25.0   # Video zamanı: kare_no / fps
        try:
            toplam = int(kaynak.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            while True:
                okundu, kare = kaynak.read()
                if not okundu:
                    break
                sonuc = oturum.isle(kare)
                galeri.guncelle(sonuc, oturum.toplam_kare)
                if oturum.toplam_kare % GOSTERIM_ARALIGI == 0:
                    goruntu_alani.image(rgb(sonuc.kare), width="stretch")
                oran = min(1.0, oturum.toplam_kare / toplam) if toplam else 0.0
                ilerleme.progress(oran, text=f"İşlenen kare: {oturum.toplam_kare}" + (f" / {toplam}" if toplam else ""))
        finally:
            kaynak.release()
            os.remove(gecici_yol)
        ilerleme.progress(1.0, text=f"Tamamlandı: {oturum.toplam_kare} kare")
    finally:
        oturum.kapat()
        st.session_state.sonuc_dosya = (oturum.ozet(), galeri.ogeler, ayarlar, adaylar)


# ---------------------------------------------------------------------------
# Sonuçlar
# ---------------------------------------------------------------------------
def adaylari_goster(adaylar: list[dict], ayarlar: AnalizAyarlari) -> None:
    """Fotoğrafta nesne işareti çıkmadığında modelin eşiğin altında gördüklerini listeler."""
    esik = ayarlar.nesne_guven
    with st.expander("Nesne işareti neden çıkmadı? (modelin eşik altında gördükleri)", expanded=True):
        if not adaylar:
            st.write("Model bu fotoğrafta hedef nesnelerden hiçbirini %2'nin üstünde bir skorla görmedi. "
                     "Nesneyi daha yakından, daha iyi ışıkta ve kadrajın ortasında çekmeyi deneyin. "
                     "Oyuncaklarda kalıcı çözüm ince ayardır (egitim_colab.md).")
            return
        st.table([{"Nesne": t["etiket"], "Model": t["sinif"], "Skor": f"%{t['guven'] * 100:.0f}"}
                  for t in adaylar])
        en_iyi = adaylar[0]["guven"]
        esik_metni = f"Şu anki güven eşiği **%{esik * 100:.0f}**. " if esik is not None else ""
        if en_iyi < GUVEN_ALT_SINIRI:
            st.write(f"{esik_metni}En yüksek aday yalnızca **%{en_iyi * 100:.0f}**: model nesneyi "
                     "pratikte görmüyor. Nesneyi daha yakından, iyi ışıkta ve kadrajın ortasında çekin. "
                     "Oyuncaklarda kalıcı çözüm ince ayardır (egitim_colab.md).")
        else:
            st.write(f"{esik_metni}En yüksek aday **%{en_iyi * 100:.0f}**. Ayarlar "
                     "sekmesinde hassasiyeti yükseltirseniz ya da *Nesne güven eşiği*ni bu değerin "
                     "altına çekerseniz işaretlenir; ancak eşik düştükçe yanlış alarm da artar.")


def sonuclari_goster(ozet: dict, galeri: list, ayarlar: AnalizAyarlari, adaylar: list | None = None) -> None:
    """Özet kartlarını, uyarı galerisini ve (fotoğrafta) eşik altı adayları çizer."""
    st.subheader("Özet")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Toplam kare", ozet["toplam_kare"])
    k2.metric("Uyarı verilen kare", ozet["uyari_kare"])
    k3.metric("Nesne uyarısı (kare)", ozet["nesne_kare"] if ayarlar.nesne else "kapalı")
    k4.metric("Poz uyarısı (kare)", ozet["poz_kare"] if ayarlar.poz else "kapalı")
    if ozet["kaydedilen"]:
        st.caption(f"{ozet['kaydedilen']} uyarı karesi tarih ve saatle kaydedildi; "
                   "**Kayıtlar** sekmesinden bakabilirsiniz.")
    if ozet.get("kayit_hatasi"):
        st.warning(ozet["kayit_hatasi"])

    if adaylar is not None:
        adaylari_goster(adaylar, ayarlar)

    st.subheader("İnsan kontrolü önerilen kareler")
    if not galeri:
        st.success("Bu girdide risk işareti oluşmadı.")
        return
    st.caption("Aşağıdaki kareler yalnızca bir görevlinin bakması için işaretlenmiştir; "
               "bir kişi hakkında yargı içermez.")
    sutunlar = st.columns(GALERI_SUTUN)
    for i, (resim, baslik) in enumerate(galeri):
        with sutunlar[i % GALERI_SUTUN]:
            st.image(resim, width="stretch")
            st.markdown(f"**{UYARI_METNI}**  \n<small>{baslik}</small>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Kayıtlar sekmesi
# ---------------------------------------------------------------------------
@st.cache_data(max_entries=1, show_spinner=False)
def kayitlari_zip(klasor: str, dosyalar: tuple[str, ...]) -> bytes:
    """Uyarı görsellerini ve CSV kaydını tek bir ZIP'te toplar (liste değişmedikçe yeniden üretilmez)."""
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, "w", zipfile.ZIP_DEFLATED) as arsiv:
        for ad in dosyalar:
            arsiv.write(Path(klasor) / ad, ad)
    return tampon.getvalue()


def kayitlar_sekmesi() -> None:
    """Diske kaydedilmiş uyarıları (önceki analizler dahil) gün ve işaret türüne göre listeler."""
    if st.session_state.canli:
        st.caption("Kamera açık. Yeni uyarılar kamera durdurulunca bu listeye eklenir.")
    kayitlar = kayitlari_oku()
    if not kayitlar:
        st.info("Henüz kaydedilmiş uyarı yok. Bir risk işareti oluştuğunda kare tarih ve saatiyle burada "
                "listelenir.")
        st.caption(f"Klasör: `{UYARI_KLASORU}`")
        return

    s1, s2, s3, s4 = st.columns([3, 3, 2, 2], vertical_alignment="bottom")
    gunler = list(dict.fromkeys(k["tarih"] for k in kayitlar))   # En yeni gün üstte
    turler = sorted({tur for k in kayitlar for tur in k["risk_isaretleri"].split(", ")})
    gun = s1.selectbox("Gün", [TUM_GUNLER, *gunler])
    tur = s2.selectbox("Risk işareti", [TUM_ISARETLER, *turler])
    if sys.platform == "win32" and s3.button("Klasörü aç", width="stretch"):
        os.startfile(UYARI_KLASORU)   # Windows Gezgini'nde açar
    dosyalar = [y.name for y in sorted(UYARI_KLASORU.glob("*.jpg"))]
    if UYARI_KAYIT_DOSYASI.exists():
        dosyalar.append(UYARI_KAYIT_DOSYASI.name)
    s4.download_button("Tümünü indir (ZIP)", kayitlari_zip(str(UYARI_KLASORU), tuple(dosyalar)),
                       file_name=f"uyarilar_{datetime.now():%Y-%m-%d_%H-%M}.zip", mime="application/zip",
                       width="stretch")

    secilen = [k for k in kayitlar if gun in (TUM_GUNLER, k["tarih"])
               and (tur == TUM_ISARETLER or tur in k["risk_isaretleri"].split(", "))]
    gosterilen = secilen[:KAYIT_GALERI_EN_FAZLA]
    st.caption(f"{len(secilen)} kayıt bulundu"
               + (f", en yeni {len(gosterilen)} tanesi gösteriliyor" if len(secilen) > len(gosterilen) else "")
               + ". Kareler yalnızca bir görevlinin bakması içindir, bir kişi hakkında yargı içermez.")
    for bas in range(0, len(gosterilen), GALERI_SUTUN):   # Satır satır: kartlar hizalı kalır
        for sutun, k in zip(st.columns(GALERI_SUTUN), gosterilen[bas:bas + GALERI_SUTUN]):
            with sutun.container(border=True):
                st.image(str(UYARI_KLASORU / k["dosya"]), width="stretch")
                st.markdown(f"**{k['tarih']} {k['saat']}**")
                st.caption(f"{k['risk_isaretleri']} · {k['kaynak']}")

    with st.expander("Tablo olarak göster"):
        st.dataframe(
            [{"Tarih": k["tarih"], "Saat": k["saat"], "Kaynak": k["kaynak"],
              "Video saniyesi": k["video_saniyesi"], "Risk işareti": k["risk_isaretleri"], "Dosya": k["dosya"]}
             for k in secilen],
            hide_index=True, width="stretch",
        )
    st.caption(f"Klasör: `{UYARI_KLASORU}`")


def hata_yakala(islev, *args):
    """Model dosyası bulunamazsa anlaşılır bir hata gösterir ve canlı modu kapatır."""
    try:
        return islev(*args)
    except FileNotFoundError as hata:
        st.session_state.canli = False   # Kamera açılamadıysa düğmeler takılı kalmasın
        st.error(str(hata))


# ---------------------------------------------------------------------------
# Ana sayfa
# ---------------------------------------------------------------------------
def canli_sekmesi(secim: dict) -> None:
    """Kamera düğmeleri, canlı görüntü ve durdurulunca özet."""
    a = st.session_state.a
    sol, sag, orta = st.columns([2, 2, 4], vertical_alignment="bottom")
    if sol.button("Kamerayı başlat", type="primary", width="stretch",
                  disabled=st.session_state.canli or not secim["model_hazir"]):
        st.session_state.canli = True
        st.session_state.pop("sonuc_canli", None)
        st.session_state.pop("sure_doldu", None)
        st.rerun()
    if sag.button("Durdur", width="stretch", disabled=not st.session_state.canli):
        st.session_state.canli = False
        st.rerun()
    with orta:
        denetim(st.number_input, "kamera", "Kamera numarası", disabled=st.session_state.canli,
                help="Dahili kamera genellikle 0'dır. Harici kamera için 1, 2... deneyin.")
    ayarlari_yaz_gerekirse()
    st.caption(OYUNCAK_NOTU)

    if st.session_state.canli:
        if hata_yakala(webcam_analiz, a["kamera"], analiz_ayarlari(a, secim["yuz"], canli=True), a["kaydet"],
                       a["ses"]):
            st.session_state.sure_doldu = True
            st.rerun()   # Kayıtlar sekmesi de yeni uyarıları göstersin
        return
    if st.session_state.get("sure_doldu"):
        st.info(f"Canlı analiz {CANLI_EN_UZUN_SANIYE // 60} dakika sınırına ulaştığı için durduruldu.")
    if "sonuc_canli" in st.session_state:
        sonuclari_goster(*st.session_state.sonuc_canli)


def dosya_sekmesi(secim: dict) -> None:
    """Video/fotoğraf yükleme, analiz ve sonuçları."""
    a = st.session_state.a
    uzantilar = sorted(u.lstrip(".") for u in GORSEL_UZANTILARI | VIDEO_UZANTILARI)
    dosya = st.file_uploader("Video veya fotoğraf yükleyin", type=uzantilar)
    st.caption(OYUNCAK_NOTU)
    if dosya is None:
        return
    if Path(dosya.name).suffix.lower() in GORSEL_UZANTILARI and a["poz"]:
        st.caption("Not: Poz analizi zaman içindeki kol hareketine baktığı için tek fotoğrafta risk işareti üretmez.")
    if st.button("Analizi başlat", type="primary", disabled=not secim["model_hazir"]):
        st.session_state.pop("sonuc_dosya", None)
        hata_yakala(dosya_analiz, dosya, analiz_ayarlari(a, secim["yuz"], canli=False), a["kaydet"])
    if "sonuc_dosya" in st.session_state:
        sonuclari_goster(*st.session_state.sonuc_dosya)


def ayarlari_yaz_gerekirse() -> None:
    """Ayarlar değiştiyse dosyaya yazar."""
    if st.session_state.a != st.session_state.yazilan:
        ayarlari_yaz(st.session_state.a)
        st.session_state.yazilan = dict(st.session_state.a)


def main() -> None:
    st.set_page_config(page_title="Okul Girişi Güvenlik Analizi", layout="wide")
    st.title("Okul Girişi Güvenlik Analizi (Prototip)")
    st.warning(f"**{KALICI_NOT}**")

    if "a" not in st.session_state:
        st.session_state.a = ayarlari_oku()
        st.session_state.yazilan = dict(st.session_state.a)
    st.session_state.setdefault("canli", False)
    for ad in VARSAYILAN_AYARLAR:   # Az önce değişen denetimler: sayfanın tamamı yeni değeri görsün
        if f"d_{ad}" in st.session_state:
            st.session_state.a[ad] = st.session_state[f"d_{ad}"]

    canli, dosya, kayitlar, ayarlar = st.tabs(["Canlı kamera", "Dosya analizi", "Kayıtlar", "Ayarlar"])
    # Sıra önemli: ayarlar analizden önce okunur; canlı kamera döngüsü bitmediği için en sona kalır
    with ayarlar:
        secim = ayarlar_sekmesi()
    if not secim["model_hazir"]:
        st.session_state.canli = False
    with dosya:
        dosya_sekmesi(secim)
    with kayitlar:
        kayitlar_sekmesi()
    with canli:
        if not secim["model_hazir"]:
            st.error("Seçilen model dosyası bulunamadı. Ayarlar sekmesinden başka bir model seçin.")
        canli_sekmesi(secim)


if __name__ == "__main__":
    main()
