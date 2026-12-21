# Okul Girişi Güvenlik Analizi (Prototip)

> **Bu sistem karar vermez, yalnızca insan kontrolüne yönlendiren risk işareti üretir.**

Görüntü işleme dersi için geliştirilen bu prototip, okul girişindeki kamera görüntüsünü
(fotoğraf, video veya webcam) işler. Amaç bir güvenlik görevlisinin dikkatini gerekli
anlara çekmektir. Sistem hiçbir kişiyi etiketlemez. Ürettiği her çıktı bir **risk işareti**dir,
son karar her zaman bir insana aittir.

## İçindekiler

- [Amaç](#amaç)
- [Sistem akışı](#sistem-akışı)
- [Proje yapısı](#proje-yapısı)
- [Kurulum](#kurulum)
- [Komut satırı kullanımı](#komut-satırı-kullanımı)
- [Web arayüzü](#web-arayüzü)
- [Değerlendirme](#değerlendirme)
- [Sonuçlar](#sonuçlar)
- [Sınırlılıklar](#sınırlılıklar)
- [Gizlilik ve etik notu](#gizlilik-ve-etik-notu)
- [Varsayımlar](#varsayımlar)

## Amaç

1. Gizlilik için görüntüdeki tüm yüzleri bulanıklaştırmak.
2. Görünen kesici alet ve silah benzeri nesneleri tespit etmek.
3. Poz tahmini ile alışılmadık kol duruşunu fark etmek: bir kol bele yakın ve sabitken
   diğer kolun normal salınması *(deneysel)*.
4. Bir risk işareti oluştuğunda kareye **"İnsan kontrolü önerilir"** yazmak ve kareyi kaydetmek.

## Sistem akışı

```mermaid
flowchart TD
    A[Girdi: fotoğraf / video / webcam] --> B[Kare oku]
    B --> C[1. Yüz bulanıklaştırma<br/>MediaPipe Face Detector + GaussianBlur]
    B -. bellekteki bulanıksız kopya .-> D[2. Nesne tespiti<br/>YOLOv8 / YOLO-World: knife, gun, ...]
    B -. bellekteki bulanıksız kopya .-> E[3. Poz analizi<br/>MediaPipe Pose: omuz, kalça, bilek]
    D --> F{Risk işareti var mı?}
    E --> F
    C --> G
    F -- Hayır --> G[Yüzleri bulanık kareyi göster / kaydet]
    F -- Evet --> H["'İnsan kontrolü önerilir' bandı<br/>+ Masaüstündeki uyarı klasörüne kayıt"]
    H --> G
    G --> I{Son kare / ESC?}
    I -- Hayır --> B
    I -- Evet --> J[Özet: toplam kare, uyarı sayısı, hangi modülden]
    J --> K[Son kararı bir insan verir]
```

Poz modülünün karar mantığı:

```
Her kare için:
  omuz/kalça/bilek görünürlüğü < 0.5  ──► kareyi atla
  gövde boyu   = |omuz ortası − kalça ortası|
  bele yakınlık = |bilek − aynı taraf kalça| / gövde boyu        (< 0.35 → bele yakın)
  salınım      = son 1.2 sn'de (bilek − kalça ortası)/gövde boyu'nun std'si
                                                       (< 0.04 → sabit, > 0.07 → salınıyor)
  aday kare    = TEK kol (bele yakın VE sabit)  VE  diğer kol salınıyor
                 (iki kol birden sabitse, örn. eller cepte → aday DEĞİL)
  aday durum 0.8 sn kesintisiz ──► poz risk işareti (kol duruşu)

Ani kol hareketi (ayrı kural, yakın mesafede de çalışır):
  ölçek        = gövde boyu; kalçalar görünmüyorsa omuz genişliği × 1.4
  bilek hızı   = son 0.35 sn'de bilek yolu (omuz ortasına göre, ölçek biriminde) / 0.35
  hız > 2.0  VE  yol ≥ 0.5  ──► "ani kol hareketi" risk işareti, 2 sn ekranda kalır
```

Pencereler kare sayısı yerine **saniye** cinsindendir (video dosyasında kare_no / fps,
canlı kamerada gerçek zaman). Böylece canlı analiz saniyede 3-5 kareye düştüğünde bile
poz modülü aynı sürede karar verir.

## Proje yapısı

```
okul-guvenlik-analizi/
├── ortak.py              # Ortak yardımcılar: model indirme, girdi türü, Türkçe metin, kare döngüsü
├── yuz_bulaniklastir.py  # MediaPipe yüz tespiti + Gauss bulanıklığı
├── nesne_tespiti.py      # YOLOv8 nesne tespiti (COCO knife/scissors veya YOLO-World ile silah benzeri)
├── pose_analizi.py       # MediaPipe Pose ile kol duruşu analizi (deneysel)
├── main.py               # Birleştirme: kare_isle(), AnalizOturumu, komut satırı
├── arayuz.py             # Streamlit web arayüzü
├── .streamlit/config.toml # Arayüz renkleri (lila; kırmızı yalnızca uyarılarda)
├── degerlendirme.py      # Test videolarıyla precision/recall
├── veri_topla.py         # İnce ayar için kendi oyuncaklarınızdan kare toplama (yüzler bulanık)
├── egitim_colab.md       # Colab'da YOLOv8 ince ayar rehberi (açıklamalı)
├── egitim_colab.ipynb    # Aynı adımların Colab'a yüklenip sırayla çalıştırılan not defteri
├── requirements.txt
├── ornek_ciktilar/       # Çıktılar, değerlendirme tablosu ve grafiği
└── modeller/             # İlk çalıştırmada inen model dosyaları (git'e eklenmez)
```

Ortak işleme mantığı tek yerdedir: `main.py` içindeki `kare_isle()` her kareyi sırasıyla
yüz → nesne → poz modüllerinden geçirir. Nesne ve poz analizi, bulanıklaştırmadan önce alınan
bellekteki bir kopya üzerinde yapılır; yüze yakın tutulan bir nesne bulanıklık kutusunda
kaybolmasın diye (deneyde yüzün altındaki bir nesnenin skoru bulanıklık yüzünden %29'dan
%11'e düşüyordu). `AnalizOturumu` sayaçları ve uyarı karelerinin
kaydını yönetir. `main.py`, `arayuz.py` ve `degerlendirme.py` aynı fonksiyonları kullanır.
Eşik değerleri her dosyanın başında sabit olarak tanımlıdır.

## Kurulum

Python 3.10 veya üstü gerekir (Windows, macOS, Linux). Geliştirme Python 3.13 ile yapıldı.
mediapipe her yeni Python sürümünü hemen desteklemeyebilir, gerekirse 3.10–3.13 kullanın.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

İlk çalıştırmada şu model dosyaları `modeller/` klasörüne kendiliğinden indirilir
(internet gerekir): MediaPipe `blaze_face_short_range.tflite`, `pose_landmarker_lite.task` ve
gerektiğinde `hand_landmarker.task` (Google'ın resmi deposundan), YOLOv8 `yolov8n.pt` (Ultralytics'in resmi deposundan).

`--model dunya` (YOLO-World) ilk kez seçildiğinde ayrıca `yolov8s-worldv2.pt` indirilir;
YOLO-World ile ilk fotoğraf analizinde de büyük model `yolov8x-worldv2.pt` (~140 MB) iner.
Metin komutlarını işlemek için Ultralytics kendiliğinden `clip` paketini kurar ve ~340 MB'lık
CLIP ağırlıklarını indirir (git ve internet gerekir, birkaç dakika sürebilir). Sonuç
`modeller/yolov8s-worldv2_<imza>.pt` olarak kaydedilir; sonraki açılışlarda CLIP gerekmez.
Kendiliğinden kurulum çalışmazsa: `pip install git+https://github.com/ultralytics/CLIP.git`

> **Windows notu:** Proje klasörünün yolu çok uzunsa (≈ 200+ karakter) sanal ortam
> içindeki bazı DLL'ler "Dosya adı veya uzantısı çok uzun" hatasıyla yüklenemeyebilir.
> Bu durumda projeyi veya `.venv` klasörünü kısa bir yola (ör. `C:\projeler\`) taşıyın.
>
> MediaPipe, model yüklenirken `Sparsity tensors may not yet be fully supported` gibi
> uyarı satırları basar. Bunlar zararsızdır.

## Komut satırı kullanımı

### Tüm sistem (`main.py`)

```bash
python main.py ornek.jpg                         # fotoğraf
python main.py video.mp4 --kaydet                # video, işlenmiş çıktı ornek_ciktilar/ içine
python main.py 0                                 # webcam (ESC ile çıkış)
python main.py 0 --model dunya                   # webcam + YOLO-World (oyuncak silah dahil)
python main.py 0 --model dunya --boyut 960       # uzaktaki küçük nesneler için (daha yavaş)
python main.py video.mp4 --model modeller/best.pt --guven 0.4
python main.py video.mp4 --poz-kapali            # bir modülü kapatma
```

| Argüman          | Açıklama                                                  |
|------------------|-----------------------------------------------------------|
| `girdi`          | Görsel yolu, video yolu veya webcam için `0`              |
| `--model`        | `dunya` (YOLO-World; fotoğrafta otomatik büyük model), `dunya-buyuk` ya da eğitilmiş model yolu (varsayılan: COCO `yolov8n.pt`) |
| `--guven`        | Nesne güven eşiği (varsayılan: COCO 0.35, YOLO-World 0.15) |
| `--boyut`        | YOLO girdi boyutu (varsayılan 640; uzak nesneler için 960/1280, daha yavaş; tek fotoğrafta en az 1280) |
| `--tarama-araligi` | Nesne taraması her N karede bir (varsayılan: webcam 2, diğerleri 1) |
| `--yuz-kapali`, `--nesne-kapali`, `--poz-kapali` | İlgili modülü kapatır     |
| `--kaydet`       | İşlenmiş görsel/videoyu `ornek_ciktilar/` içine kaydeder  |
| `--gosterme`     | Pencere açmaz (sunucu veya otomatik test için)            |

Bir risk işareti oluştuğunda kareye kırmızı çerçeve ve **"İnsan kontrolü önerilir"** bandı
eklenir. Kare otomatik olarak **Masaüstündeki `Okul Güvenlik Uyarıları`** klasörüne tarih ve
saatle kaydedilir. Klasör yoksa ilk uyarıda oluşturulur. Masaüstü, OneDrive'a taşınmış veya
adı "Masaüstü" olsa da Windows'a sorularak bulunur. Masaüstü bulunamazsa (ör. sunucuda)
kareler `ornek_ciktilar/uyarilar/` içine kaydedilir; `main.py` başındaki
`UYARI_MASAUSTUNE = False` ile de proje klasörüne dönülebilir.

- **Dosya adı:** `2026-12-21_18-01-29_webcam_kare00042_nesne.jpg` (tarih_saat_kaynak_kare_risk işareti).
- **Görselin sağ alt köşesi:** `21.12.2026 18:01:29` damgası.
- **`uyari_kaydi.csv`:** Her kayıt için bir satır (tarih, saat, kaynak, kare, video saniyesi,
  risk işaretleri, dosya adı). Dosya `;` ayırıcılı ve UTF-8 BOM'lu olduğu için Türkçe Excel'de
  doğrudan doğru açılır. Dosya Excel'de açıkken yeni satır yazılamaz; görsel yine kaydedilir
  ve arayüz bir uyarı gösterir.

Uyarı sürerken diskin dolmaması için en fazla 15 karede bir kayıt yapılır. Program sonunda
şu özet yazdırılır:

```
========== ÖZET ==========
Toplam kare                 : 412
Uyarı verilen kare          : 37
  - nesne modülünden        : 30
  - poz modülünden          : 7  (kol duruşu / ani kol hareketi)
Kaydedilen uyarı karesi     : 5
Bu sistem karar vermez, yalnızca risk işareti üretir.
```
*(Sayılar örnektir.)*

### Modülleri tek başına çalıştırma

```bash
python yuz_bulaniklastir.py ornek.jpg --kaydet
python nesne_tespiti.py video.mp4 --kaydet --guven 0.3
python nesne_tespiti.py 0 --model modeller/best.pt
python pose_analizi.py video.mp4
```

Yüz bulanıklaştırmada `--guven` varsayılanı 0.6'dır. MediaPipe'ın kısa mesafe yüz modeli
uzaktaki küçük yüzleri kaçırdığı için kare ayrıca örtüşen parçalara bölünüp taranır
(`yuz_bulaniklastir.py` içinde `PARCALI_TARAMA`).

**Nesne modeli seçenekleri.** COCO veri setinde silah sınıfı yoktur, bu yüzden üç seçenek vardır:

| Seçenek | Ne tanır | Eğitim |
|---------|----------|--------|
| Varsayılan (COCO `yolov8n.pt`) | bıçak, makas | Gerekmez |
| `--model dunya` (YOLO-World `yolov8s-worldv2`) | "gun", "pistol", "toy gun", "knife", "scissors" metinleri | Gerekmez (açık sözcük dağarcıklı, sıfır atış) |
| `--model dunya-buyuk` (YOLO-World `yolov8x-worldv2`) | Aynı metinler; belirgin biçimde daha isabetli | Gerekmez; CPU'da fotoğraf başına ~6 sn, canlı kamera için yavaş |
| `--model modeller/best.pt` | Veri setindeki sınıflar | [egitim_colab.md](egitim_colab.md) ile ince ayar |

YOLO-World metin komutlarıyla çalıştığı için hiç eğitim yapmadan oyuncak silahla hızlı bir
deneme yapmayı sağlar. Ancak doğruluğu ince ayarlı bir modelden düşüktür. Rapordaki asıl
sonuçlar için ince ayarlı model önerilir. Aranan metinler `nesne_tespiti.py` içindeki
`DUNYA_SINIFLARI` listesindedir ("toy pistol", "plastic toy gun", "kitchen knife" gibi
oyuncak ve nesne tarifleri eşleşme şansını artırır).

**Ek model: kendi oyuncağımız.** YOLO-World, denemelerde kullanılan oyuncak tabancayı canlı
kamerada tanımadı (tarif sözcüklerini, çözünürlüğü ve eşiği değiştirmek de yetmedi). Bu yüzden
COCO ön eğitimli `yolov8n`, o oyuncağın kendi çekimlerimizle eğitildi: `veri_topla.py` ile 200
oyuncaklı ve 100 oyuncaksız kare toplandı, kutular taslak bir modelle çıkarılıp gözle kontrol
edildi, 5 belirsiz kare atıldı, eğitim karelerine hareket bulanıklığı ve gürültü eklenmiş
kopyalar katıldı ve 16 epoch eğitildi (CPU). `modeller/oyuncak_silah.pt` varsa YOLO-World
seçiliyken onunla **birlikte** çalışır; bıçak ve makası yine YOLO-World arar. Eşiği %40'tır ve
hassasiyet seçiminden etkilenmez.

| Sınama (640 piksel, eşik %40) | Oyuncak bulunan kare | Oyuncaksız karede yanlış tespit |
|-------------------------------|----------------------|---------------------------------|
| Aynı çekimden ayrılan kareler (eğitimde yok) | 39 / 39 | 0 / 21 |
| Önceki denemelerin uyarı kareleri (farklı açı ve ışık) | 8 / 12 | 1 / 12 (makas) |

Kaçan karelerin çoğunda oyuncak hızlı hareketten bulanıktır. Sonuçlar **tek bir oyuncak ve tek
bir ev ortamı** içindir: başka oyuncaklarda, ışıkta veya mekânda başarı düşebilir. Ağırlık
dosyası ve kareler depoda yoktur; dosya yoksa program yalnızca YOLO-World ile çalışır.

**Skorlar neden düşük?** YOLO-World oyuncağınızı hiç görmeden yalnızca metinle eşleştirir.
Bu yüzden doğru tespitler de çoğunlukla %10–30 skor alır. Oyuncakların renk ve dokusu,
modelin öğrendiği gerçek nesne fotoğraflarından farklıdır. Webcam'in düşük çözünürlüğü ve
hareket bulanıklığı da skoru düşürür.

Fotoğraflarda YOLO-World seçiliyken otomatik olarak **büyük model** (`yolov8x-worldv2`)
kullanılır. Bir denemede, yandan görünen bir tabancayı küçük model %3 skorla, büyük model
%51 skorla buldu; silahsız test görsellerinde büyük model %5 eşikte bile tespit üretmedi.
Ek arama kelimeleri ve parçalı tarama küçük modelde belirgin fayda sağlamadı. "Silah tutan
kişi" gibi kişiyi tarif eden kelimeler skoru artırsa da bilerek kullanılmaz: sistem kişiyi
değil, yalnızca nesneyi işaretler. Kalıcı çözüm, kendi oyuncaklarınızla ince ayardır:

```bash
python veri_topla.py --sinif oyuncak_silah --adet 200   # webcam'den kare toplar, yüzler bulanık
python veri_topla.py --sinif oyuncak_bicak --adet 200
python veri_topla.py --sinif negatif --adet 120         # telefon, cüzdan, boş el
```

Ardından [egitim_colab.md](egitim_colab.md) içindeki "Seçenek C: Kendi oyuncaklarınızla
veri seti" adımlarıyla Roboflow'da etiketleyin ve [egitim_colab.ipynb](egitim_colab.ipynb)
not defterini Colab'a yükleyip hücreleri sırayla çalıştırın.

**Zamansal teyit ve uyarı tutma.** Düşük eşikle çalışmak yanlış alarmı artırır. Bunu
dengelemek için video ve webcam'de nesne risk işareti yalnızca son 5 taramanın en az 3'ünde
tespit varsa onaylanır (`nesne_tespiti.py`: `TEYIT_PENCERE`, `TEYIT_EN_AZ`). Onaylanan
uyarı, nesne bir an görünmez olsa (döndürme, el arkasında kalma) bile **3 saniye** sürer
ve son görülen kutu ince çizgiyle "(son görülme)" notuyla ekranda kalır
(`UYARI_TUTMA_SANIYE`). Teyit bekleyen tespitler sarı kutuyla gösterilir. Tek fotoğrafta
teyit uygulanmaz.

**Uzaktaki nesneler.** YOLO kareyi 640 piksele küçültür; 2-3 m uzaktaki oyuncak birkaç
piksele iner. `--boyut 960` veya `--boyut 1280` (arayüzde "Uzak nesne hassasiyeti")
küçük nesneleri yakalar ama taramayı yaklaşık 2 ve 4 kat yavaşlatır. Kalıcı çözüm, veri
toplarken nesneyi uzaktan da göstermek ve ince ayar yapmaktır.

**Tek uyarı, kategori seçimi yok.** Silah benzeri nesne, kesici alet ve makas aynı
"İnsan kontrolü önerilir" uyarısını tetikler; kullanıcının kategori seçmesi gerekmez.
Kutunun üstündeki tür etiketi yalnızca görevliye neye bakacağını söyler. İnce ayarda
tüm nesneleri tek bir `riskli_nesne` sınıfıyla etiketlemek de mümkündür (bkz.
[egitim_colab.md](egitim_colab.md)).

**Canlı kamerada hız.** Kamera ayrı bir iş parçacığında okunur ve analiz her zaman en
yeni kareyle yapılır; analiz yavaş olsa da görüntü geriden gelmez (`ortak.CanliKamera`).
Webcam'de nesne taraması varsayılan olarak 2 karede bir yapılır (`--tarama-araligi`),
aradaki karelerde son kutular kullanılır.

## Web arayüzü

```bash
streamlit run arayuz.py
```

Tarayıcıda `http://localhost:8501` açılır.

Üstte dört sekme vardır ve kalıcı not ("Sistem kesin karar vermez. Yalnızca bir insanı uyaran
risk işareti üretir.") hepsinde görünür.

- **Canlı kamera:** *Kamerayı başlat* ile bilgisayarın kamerası açılır, her kare anında
  analiz edilir. Risk işareti oluştuğunda görüntüye ve üstteki duruma "İnsan kontrolü
  önerilir" yazılır. *Durdur* ile kamera kapanır, özet ve uyarı galerisi gösterilir.
  **Sesli uyarı:** Nesne ve ani kol hareketi işaretleri aynı anda varsa tarayıcıda kısa bir
  ses çalar, ikisi sürdükçe en sık 4 saniyede bir tekrarlanır. Tek işarette ses çalmaz. Ses
  de kesin karar değildir, yalnızca görevlinin ekrana bakmasını ister.
  Unutulan kamera 10 dakika sonra kendiliğinden kapanır. Kol duruşu analizi için kameradan
  2-3 m uzaklaşın: omuzlar, kalçalar ve bilekler görünmelidir.
- **Dosya analizi:** Video veya fotoğraf yüklenir; ilerleme çubuğu, özet kartları ve uyarı
  kareleri gösterilir. Tek fotoğrafta hız sorun olmadığı için nesne tespiti otomatik olarak
  yüksek çözünürlükte (1280) yapılır. Nesne işareti çıkmazsa "Nesne işareti neden çıkmadı?"
  bölümü modelin eşiğin altında gördüğü adayları skorlarıyla gösterir; böylece nesnenin hiç
  görülmediği mi, yoksa düşük skorla mı görüldüğü anlaşılır. Yüklenen videonun geçici kopyası
  işlendikten sonra silinir.
- **Kayıtlar:** Masaüstündeki `Okul Güvenlik Uyarıları` klasörüne kaydedilen kareleri, önceki
  analizler dahil, tarih ve saatle kartlar halinde listeler (en yeni üstte). Gün ve risk
  işareti türüne göre süzülebilir. *Tümünü indir (ZIP)* görselleri ve CSV kaydını tek dosyada
  indirir; Windows'ta *Klasörü aç* klasörü Dosya Gezgini'nde açar. Kamera açıkken oluşan yeni
  kayıtlar, kamera durdurulunca listeye eklenir.
- **Ayarlar:** Tek bir **Hassasiyet** seçimi (aşağıdaki tablo), modülleri açma/kapama ve
  kayıt kutusu, sesli uyarıyı açma/kapama ve *Sesi dene* düğmesi. Model seçimi, tek tek
  eşikler, çözünürlük ve tarama aralığı kapalı duran *Gelişmiş ayarlar* bölümündedir. *Eşikleri elle ayarla* işaretlenirse kaydırıcılar
  hassasiyet seçiminin yerine geçer. Kamera açıkken bir ayar değiştirilirse kamera durur.

| Hassasiyet | Nesne eşiği (YOLO-World / diğer) | Ani kol hareketi | Kol duruşu süresi |
|------------|----------------------------------|------------------|-------------------|
| Düşük      | 0.25 / 0.50                      | 2.5              | 1.2 sn            |
| Dengeli    | 0.15 / 0.35                      | 2.0              | 0.8 sn            |
| Yüksek     | 0.10 / 0.25                      | 1.5              | 0.6 sn            |

"Dengeli" modüllerin varsayılan eşikleridir. Düşük ve Yüksek ölçülmüş en iyi değerler değil,
başlangıç değerleridir. Seçimler `arayuz_ayarlari.json` dosyasında saklanır ve sonraki açılışta
hatırlanır (dosya depoya girmez). Gizlilik için bunun tek istisnası yüz bulanıklaştırmadır:
kapatılsa bile sayfa her açıldığında açık başlar. Arayüzde varsayılan model YOLO-World'dür,
çünkü COCO modeli oyuncak silahı tanımaz.

<!-- Ekran görüntülerini ornek_ciktilar/ içine koyup aşağıdaki satırları güncelleyin -->
| Başlangıç ekranı | Analiz sonucu ve galeri |
|------------------|-------------------------|
| *ekran görüntüsü: `ornek_ciktilar/arayuz_baslangic.png`* | *ekran görüntüsü: `ornek_ciktilar/arayuz_sonuc.png`* |

## Değerlendirme

Test dosyaları `test_videolari/` klasörüne konur (klasör `.gitignore` içindedir, kişisel
veri depoya girmez). Etiket dosya adının önekinden okunur:

| Önek         | Senaryo                                   | Beklenen      |
|--------------|-------------------------------------------|---------------|
| `nesneli_`   | Elde görünür **oyuncak/maket** nesne      | Alarm         |
| `nesnesiz_`  | Normal geçiş                              | Alarm yok     |
| `telefon_`   | Elde telefon (zor negatif)                | Alarm yok     |
| `cep_`       | Eller cepte (poz için zor negatif)        | Alarm yok     |

```bash
python degerlendirme.py
python degerlendirme.py --klasor test_videolari --model modeller/best.pt
```

Bir dosyada en az 3 kare uyarı oluşursa o dosya "alarm verdi" sayılır. Çıktılar:

- `ornek_ciktilar/degerlendirme_sonuclari.csv`: dosya bazında ayrıntı
- `ornek_ciktilar/degerlendirme_tablosu.md`: doğru alarm, yanlış alarm, kaçırılan, precision, recall
- `ornek_ciktilar/degerlendirme_grafik.png`: sonuç sayıları ve kategoriye göre alarm oranı

Precision = doğru alarm / (doğru alarm + yanlış alarm), Recall = doğru alarm / (doğru alarm + kaçırılan).

## Sonuçlar

<!-- degerlendirme.py çalıştırıldıktan sonra degerlendirme_tablosu.md'deki değerleri buraya aktarın -->

| Model | Test dosyası | Doğru alarm | Yanlış alarm | Kaçırılan | Precision | Recall |
|-------|--------------|-------------|--------------|-----------|-----------|--------|
| yolov8n (COCO) | _doldurun_ | | | | | |
| yolov8n (ince ayarlı) | _doldurun_ | | | | | |

Model düzeyindeki (görsel başına) metrikler için [egitim_colab.md](egitim_colab.md) içindeki
precision / recall / mAP tablosuna bakın.

<!-- degerlendirme.py çalıştırıldıktan sonra aşağıdaki satırın başındaki yorumu kaldırın -->
<!-- ![Değerlendirme grafiği](ornek_ciktilar/degerlendirme_grafik.png) -->
*Grafik için yer: `ornek_ciktilar/degerlendirme_grafik.png`*

## Sınırlılıklar

- **Kamera yalnızca görüneni yakalar.** Çantada, cepte veya giysi altındaki nesneler
  tespit edilemez. Sistem bir arama veya tarama aracı değildir.
- **COCO modeli sınırlıdır.** Yalnızca `knife` ve `scissors` sınıfları vardır, silah sınıfı
  yoktur. Küçük veya kısmen kapalı nesnelerde doğruluk düşüktür.
- **YOLO-World bir kısayoldur.** Eğitimsiz çalışır ama yanlış alarm ve kaçırma oranı ince
  ayarlı modelden yüksektir. Saç kurutma makinesi, matkap, siyah bir telefon gibi nesneleri
  silah sanabilir. Ayrıca oyuncak ile gerçek nesneyi ayırt etmez, ayırt etmesi de beklenmez.
- **Hız:** YOLO-World ve parçalı yüz taraması CPU'da kareyi yavaşlatır (bu geliştirme
  bilgisayarında tüm modüller açıkken ~3–7 kare/sn). Canlı kamerada ayrıntılı yüz taraması
  kapalı ve nesne taraması 2 karede birdir; daha fazla hız için tarama aralığı artırılabilir
  ya da ince ayarlı `yolov8n` modeli kullanılabilir (YOLO-World'den belirgin biçimde hızlı).
- **Poz modülü deneyseldir.** Bir kolun belde sabit durmasının çanta veya telefon taşıma,
  sakatlık, soğuk hava gibi pek çok masum nedeni olabilir. Ani kol hareketi de el sallama,
  selamlaşma, bir şey yakalama gibi masum hareketlerle oluşabilir. Bu modül yalnızca zayıf bir
  işarettir ve tek kişiyi izler (MediaPipe `num_poses=1`). Kalabalıkta kişi takibi yapmaz.
  Tek fotoğrafta zaman bilgisi olmadığı için risk işareti üretmez. Kalçalar kadrajda
  değilse (kameraya çok yakın durma) kol duruşu kuralı kareleri atlar; ani kol hareketi
  kuralı ise omuzlar görünür oldukça çalışır. Gövdenin tamamının ani hareketi (koşma,
  öne atılma) izlenmez; okul girişinde koşan öğrenciler sürekli yanlış alarm üretirdi.
- **Yanlış alarm riski vardır.** Telefon, anahtar, tarak gibi nesneler kesici alet sanılabilir.
  Bu yüzden her uyarı yalnızca "insan kontrolü önerilir" anlamına gelir.
- **Yüz bulanıklaştırma kusursuz değildir.** Profilden, çok uzaktan veya kısmen kapalı
  görünen yüzler kaçabilir. Gerçek kullanımda kaçan yüzler için ek önlem gerekir. Ters yönde
  de hata olur: uzak yüzleri bulmak için yapılan parçalı tarama, kameraya uzatılmış bir eli
  yüz sanabilir. Bunu azaltmak için yalnızca parçalarda bulunan, tam karede görülmeyen ve skoru
  0.8'in altındaki adaylar MediaPipe el algılayıcısına sorulur; aday kutunun %40'ından fazlası
  el ise aday yüz sayılmaz. Denemede bu kural silah tutan bir eli eledi; döndürülmüş, küçültülmüş
  ve karartılmış 24 gerçek yüz görselinde hiçbir yüzü elemedi ve eli yüzünün yarısını kapatan
  bir kişide yüz yine bulanıklaştırıldı. Kural yine de kusursuz değildir: el algılayıcının
  görmediği bir el bulanık kalabilir. (Yüz ağı modeliyle doğrulama da denendi; gerçek bir yüzü
  elediği için kullanılmadı.)
- Işık, kamera açısı ve çözünürlük tüm modüllerin başarısını doğrudan etkiler.
- Test verisi küçük ve kurgusaldır. Sonuçlar gerçek bir okul ortamına genellenemez.

## Gizlilik ve etik notu

- **Yüz bulanıklaştırma:** Ekranda gösterilen, kaydedilen uyarı karelerinde ve işlenmiş
  videolarda yüzler her zaman bulanıktır. Nesne ve poz modelleri ise kareyi bulanıklaştırmadan
  önce alınan bir kopya üzerinde çalışır; bu kopya yalnızca o kare işlenirken bellekte tutulur,
  hiçbir yerde gösterilmez ve kaydedilmez.
- **Kişisel veri saklanmaz:** Sistem kimlik tanıma yapmaz, yüz verisi veya kişi profili
  tutmaz. Arayüze yüklenen videolar işlemden sonra silinir. Uyarı karelerinin kaydı
  arayüzde varsayılan olarak kapalıdır. Test videoları ve uyarı kareleri `.gitignore`
  ile depo dışında tutulur.
- **Yasal çerçeve:** Okul ortamında görüntü işlemek 6698 sayılı **Kişisel Verilerin Korunması
  Kanunu (KVKK)** kapsamındadır. Gerçek bir kurulum öncesinde **okul yönetiminin yazılı izni**,
  aydınlatma metni ve gerekiyorsa veli onayı alınmalıdır. Öğrenciler çocuk olduğu için
  ayrıca hassas davranılmalıdır.
- **Dil:** Sistem hiçbir kişiyi suçlayan veya etiketleyen bir ifade kullanmaz. Yalnızca
  "risk işareti" ve "insan kontrolü önerilir" ifadeleri kullanılır.
- **Test verisi:** Gerçek silah veya keskin alet görüntüsü indirilmez, üretilmez,
  kullanılmaz. Testler yalnızca **oyuncak, plastik veya maket** nesnelerle ve görüntüsü
  alınmasına izin veren gönüllülerle yapılır.

## Varsayımlar

- **Veri seti:** İnce ayar için belirli bir veri seti şart koşulmadığından Roboflow Universe
  veya Kaggle'daki YOLOv8 biçimli herhangi bir açık "knife / weapon detection" veri seti
  varsayılmıştır (bkz. [egitim_colab.md](egitim_colab.md)).
- **YOLO-World:** COCO silah sınıfı içermediği ve canlı kamerada oyuncak silahla eğitimsiz
  deneme istendiği için Ultralytics'in YOLO-World modeli seçenek olarak eklenmiştir.
  Komut satırında varsayılan model yine COCO'dur.
- **Ek model `oyuncak_silah.pt`:** Şartnamede yoktur; canlı kamerada oyuncak tabanca
  tanınmadığı için eklenmiştir (bkz. "Ek model: kendi oyuncağımız").
- **MediaPipe API:** Güncel mediapipe sürümlerinde eski `mp.solutions` API'si kaldırıldığı için
  **Tasks API** (`FaceDetector`, `PoseLandmarker`) kullanılmıştır.
- **Ek dosya `ortak.py`:** Görsel/video/webcam döngüsü, model indirme ve Türkçe metin
  çizimi bütün modüllerde ortak olduğundan kod tekrarını önlemek için eklenmiştir.
  OpenCV'nin yerleşik yazı tipi "İ, ş, ğ" gibi harfleri çizemediği için metinler
  matplotlib ile gelen DejaVuSans yazı tipiyle Pillow üzerinden yazılır.
- **Poz eşikleri** (0.35 / 0.04 / 0.07 / 0.8 sn; ani hareket 2.0 gövde boyu/sn, en az 0.5 yol,
  omuz genişliği × 1.4 ≈ gövde boyu) sentetik testlerle seçilmiş başlangıç
  değerleridir. Gerçek videolarla arayüzdeki kaydırıcılar kullanılarak ayarlanmalıdır.
- Bir dosyanın "alarm verdi" sayılması için en az 3 uyarı karesi gerekir (tek karelik titremeler sayılmaz).
- **Uyarı tutma süresi (3 sn) ve canlı kamerada 2 karede bir tarama** hız ile kararlılık
  arasında seçilmiş başlangıç değerleridir.
- **Ek dosya `egitim_colab.ipynb`:** `egitim_colab.md` adımlarının hazır Colab not defteri
  sürümüdür; yeni başlayanların kodu kopyalamadan hücreleri sırayla çalıştırması için eklenmiştir.
- **Uyarı klasörü:** Şartnamede uyarı kareleri için `ornek_ciktilar/uyarilar/` belirtilmişti.
  Görevlinin kareleri kolayca bulabilmesi için varsayılan konum Masaüstündeki
  `Okul Güvenlik Uyarıları` klasörü yapıldı. Masaüstü bulunamazsa veya `UYARI_MASAUSTUNE = False`
  yapılırsa şartnamedeki klasör kullanılır.
- **Ek dosya `veri_topla.py`:** Kendi oyuncaklarınızla ince ayar için eklenmiştir. Toplanan
  kareler `veri_seti/` altında tutulur ve `.gitignore` ile depo dışında kalır.
