# YOLOv8 İnce Ayar Rehberi (Google Colab)

Bu rehber, COCO modelinde bulunmayan **silah benzeri nesne** sınıfını da tanıyabilmek
için YOLOv8'in Google Colab'da hazır bir veri setiyle nasıl ince ayarlanacağını anlatır.
Eğitilen model, projede `--model` argümanıyla kullanılır.

> Model bir karar vermez. Ürettiği tespitler yalnızca insan kontrolüne yönlendiren
> risk işaretleridir.

## Hızlı başlangıç: hazır not defteri

Kodu tek tek kopyalamak yerine [egitim_colab.ipynb](egitim_colab.ipynb) dosyasını kullanın:

1. [colab.research.google.com](https://colab.research.google.com) adresini açın ve
   Google hesabınızla giriş yapın.
2. **Dosya → Not defteri yükle → Yükle** sekmesinden `egitim_colab.ipynb` dosyasını seçin.
3. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU → Kaydet**.
4. Hücreleri yukarıdan aşağıya ▶ düğmesiyle (veya `Shift + Enter`) sırayla çalıştırın.
   Veri seti adımında A (Roboflow API) **veya** B (zip yükleme) hücresinden yalnızca birini
   çalıştırın; sonra "data.yaml'ı düzeltin" hücresine devam edin.
5. Son hücre `best.pt` dosyasını indirir. Dosyayı projedeki `modeller/` klasörüne koyun,
   arayüzde **Nesne modeli → Eğitilmiş model** seçin.

Not defterine gelmeden önce yapılacaklar (veri toplama ve etiketleme) aşağıdaki
**Seçenek C**'de anlatılır. Bölümlerin ayrıntılı açıklaması bu dosyanın devamındadır.

## Varsayımlar

- **Veri seti:** Belirli bir veri seti şart koşulmadığı için Roboflow Universe veya
  Kaggle'da **YOLOv8 biçiminde** dışa aktarılabilen, `knife` ve `gun`/`pistol` sınıfları
  içeren herhangi bir açık "knife / weapon detection" veri seti varsayılmıştır.
  Lisansının eğitim amaçlı kullanıma izin verdiğini kontrol edin.
- **Başlangıç modeli:** `yolov8n.pt` (en küçük model; webcam'de gerçek zamanlıya yakın).
- **Donanım:** Colab'ın ücretsiz T4 GPU'su.
- Projedeki test videoları yalnızca **oyuncak, plastik veya maket** nesnelerle çekilir.
- **Önerilen yol:** Testte kullanacağınız oyuncakların kendi kamera görüntüleriyle
  ince ayar (aşağıda Seçenek C).

## 1. Colab ortamını hazırlama

`Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` seçin.

```python
!nvidia-smi                 # GPU görünüyor mu?
!pip install -q ultralytics
import ultralytics
ultralytics.checks()
```

## 2. Veri setini indirme

### Seçenek A: Roboflow

Roboflow'da veri setini açın, **Download Dataset → YOLOv8** seçin; size verilen kod
aşağıdakine benzer. API anahtarınızı not defterine açıkça yazmak yerine Colab'ın
**Gizli Anahtarlar (Secrets)** bölümüne `ROBOFLOW_API_KEY` adıyla ekleyin.

```python
!pip install -q roboflow
from google.colab import userdata
from roboflow import Roboflow

rf = Roboflow(api_key=userdata.get("ROBOFLOW_API_KEY"))
proje = rf.workspace("<calisma-alani>").project("<proje-adi>")
veri = proje.version(1).download("yolov8")
VERI_YAML = f"{veri.location}/data.yaml"
```

### Seçenek B: Kaggle

`kaggle.json` dosyanızı Colab Secrets'a ekledikten sonra:

```python
!pip install -q kaggle
!kaggle datasets download -d <kullanici>/<veri-seti-adi> -p /content/veri --unzip
VERI_YAML = "/content/veri/data.yaml"   # klasör yapısına göre düzenleyin
```

Kaggle veri seti YOLO biçiminde değilse etiketleri `sinif x_merkez y_merkez genislik yukseklik`
(0-1 arası) biçimine dönüştürmeniz gerekir.

### Seçenek C: Kendi oyuncaklarınızla veri seti (önerilen)

Hazır veri setleri çoğunlukla gerçek nesne fotoğraflarından oluşur, oyuncak nesnelerde
skorlar düşük kalır. En iyi sonuç, testte kullanacağınız oyuncakların kendi kamera
görüntülerinizle eğitilmesiyle alınır. Bir hazır veri setiyle birleştirmek de mümkündür.

**1) Kare toplama (bilgisayarınızda)**

`veri_topla.py` webcam'den belirli aralıklarla kare kaydeder. Kayıtta yüzler bulanıklaştırılır.
Kareler `veri_seti/ham/<sinif>/` klasörüne gider (bu klasör `.gitignore` içindedir).

```bash
python veri_topla.py --sinif oyuncak_silah --adet 200
python veri_topla.py --sinif oyuncak_bicak --adet 200
python veri_topla.py --sinif negatif --adet 120      # telefon, cüzdan, anahtar, boş el
```

İpuçları:
- Her sınıf için en az 200 kare toplayın, mümkünse **2–3 ayrı oturumda** ve farklı yerlerde
  (oda, koridor, pencere önü) çekin.
- Nesneyi farklı açılardan, yakın ve **uzak (2-4 m)**, kısmen elle örtülü gösterin. Uzak
  kareler olmazsa model uzaktaki nesneyi tanımayı öğrenemez. Yalnızca "kameraya
  dik tutulmuş" kareler modeli kırılgan yapar.
- **Negatif kareler** (telefon, cüzdan, boş el) yanlış alarmı azaltır. Bunlar etiketsiz bırakılır.
- Dosya adındaki tarih-saat (`oyuncak_silah_20261219_153000_0001.jpg`) çekim oturumunu gösterir.

**2) Roboflow'da etiketleme**

1. [roboflow.com](https://roboflow.com)'da **Object Detection** türünde yeni bir proje açın.
2. `veri_seti/ham/` altındaki klasörleri yükleyin.
3. Her nesnenin etrafına kutu çizin. Sınıf adları: **`toy_gun`** ve **`toy_knife`**.
   (`nesne_tespiti.py` adında "gun" veya "knife" geçen sınıfları kendiliğinden tanır ve
   "silah benzeri nesne" / "kesici alet" etiketiyle gösterir.)
   **Tek sınıf da olur:** Kategori ayrımı istemiyorsanız tüm nesneleri tek bir
   **`riskli_nesne`** sınıfıyla etiketleyin. Uyarı davranışı değişmez (proje zaten her türde
   aynı "İnsan kontrolü önerilir" uyarısını verir); tek sınıf etiketlemeyi hızlandırır ve
   az veriyle biraz daha kararlı sonuç verebilir. Hedef sınıf adı tanınmazsa proje modelin
   bütün sınıflarını kullanır.
4. Negatif kareleri kutu çizmeden "null" (etiketsiz) olarak işaretleyin.
5. Bölme: %70 eğitim, %20 doğrulama, %10 test. **Aynı oturumun karelerini aynı kümede
   tutmaya çalışın.** Ardışık kareler birbirine çok benzediğinden aksi durumda test
   sonuçları gerçekte olduğundan iyi görünür.
6. Ön işleme: 640×640'a yeniden boyutlandırma. Artırma (augmentation): yatay çevirme,
   parlaklık ±%25, bulanıklık ≤1.5 px, döndürme ±10°, çıktı ×3.
7. **Generate → Export → YOLOv8** seçip yukarıdaki Seçenek A kodunu kullanın.

**3) Eğitim ayarı (küçük veri seti için)**

```python
model = YOLO("yolov8n.pt")
model.train(data=VERI_YAML, epochs=80, imgsz=640, batch=16, patience=20,
            project="okul_guvenlik", name="yolov8n_oyuncak")
```

Birkaç yüz karelik bir veri setinde Colab T4 ile eğitim genellikle 10–20 dakika sürer.
Eğitim sonrası adımlar (değerlendirme ve modeli indirme) aşağıdakiyle aynıdır:

```bash
python main.py 0 --model modeller/best.pt
streamlit run arayuz.py      # Nesne modeli: "Eğitilmiş model"
```

### data.yaml kontrolü

```python
!cat {VERI_YAML}
```

Beklenen biçim (yollar veri setine göre değişir):

```yaml
train: ../train/images
val: ../valid/images
test: ../test/images
nc: 2
names: ["gun", "knife"]
```

`nesne_tespiti.py`, sınıf adlarında `knife`, `scissors`, `gun`, `pistol`, `handgun`,
`rifle` veya `weapon` geçiyorsa bunları kendiliğinden tanır ve Türkçe etiketle gösterir.
Bu adlardan hiçbiri yoksa modelin bütün sınıflarını kullanır.

## 3. Eğitim

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")       # COCO ön eğitimli ağırlıklardan başla
sonuc = model.train(
    data=VERI_YAML,
    epochs=50,
    imgsz=640,
    batch=16,
    patience=10,                 # 10 epoch iyileşme olmazsa erken dur
    project="okul_guvenlik",
    name="yolov8n_kesici_alet",
)
```

Komut satırı karşılığı:

```bash
!yolo detect train model=yolov8n.pt data={VERI_YAML} epochs=50 imgsz=640 batch=16 patience=10
```

Eğitim bitince en iyi ağırlıklar şurada olur:
`okul_guvenlik/yolov8n_kesici_alet/weights/best.pt`

## 4. Değerlendirme

```python
model = YOLO("okul_guvenlik/yolov8n_kesici_alet/weights/best.pt")
metrikler = model.val(data=VERI_YAML, split="test")   # test bölümü yoksa split="val"

print(f"Precision : {metrikler.box.mp:.3f}")
print(f"Recall    : {metrikler.box.mr:.3f}")
print(f"mAP@0.5   : {metrikler.box.map50:.3f}")
print(f"mAP@.5:.95: {metrikler.box.map:.3f}")

# Sınıf bazında mAP@0.5:0.95
for i, ad in model.names.items():
    print(f"{ad:>10}: {metrikler.box.maps[i]:.3f}")
```

Ultralytics doğrulama klasörüne şu çıktıları kendiliğinden kaydeder:

| Dosya | Ne gösterir |
|-------|-------------|
| `confusion_matrix.png`, `confusion_matrix_normalized.png` | Hangi sınıfın hangisiyle karıştığını, kaçırılan nesneleri (background sütunu) |
| `PR_curve.png` | Precision-Recall eğrisi |
| `F1_curve.png`, `P_curve.png`, `R_curve.png` | Güven eşiğine göre F1, precision ve recall |
| `results.png` (eğitim klasöründe) | Epoch başına kayıp ve metrikler |

Görselleri not defterinde göstermek için:

```python
from IPython.display import Image, display
display(Image(filename=f"{metrikler.save_dir}/confusion_matrix_normalized.png", width=600))
display(Image(filename=f"{metrikler.save_dir}/PR_curve.png", width=600))
```

### Sonuçları rapora aktarma

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|-------|-----------|--------|---------|--------------|
| yolov8n (COCO, yalnızca knife/scissors) | – | – | – | – |
| yolov8n (ince ayarlı) | _doldurun_ | _doldurun_ | _doldurun_ | _doldurun_ |

**Yorumlama ipuçları:**
- Bu projede **recall** önemlidir: kaçırılan nesne, yanlış alarmdan daha maliyetlidir.
  Ancak çok düşük güven eşiği yanlış alarmları artırır ve insan kontrolünün değerini düşürür.
- `F1_curve.png`'deki tepe noktası, `--guven` için iyi bir başlangıç eşiğidir.
- Karışıklık matrisinde telefon, cüzdan, anahtar gibi nesnelerin silah sanılması
  sık görülür. Veri setine bu tür "zor negatif" görseller eklemek yanlış alarmı azaltır.
- Aynı videodan çıkarılmış kareler hem eğitim hem test kümesine düşerse metrikler
  gerçekte olduğundan iyi görünür (veri sızıntısı).

## 5. Modeli projede kullanma

```python
from google.colab import files
files.download("okul_guvenlik/yolov8n_kesici_alet/weights/best.pt")
```

İndirilen dosyayı projedeki `modeller/` klasörüne koyun (bu klasör `.gitignore`
içindedir, ağırlıklar depoya eklenmez):

```bash
python nesne_tespiti.py ornek.jpg --model modeller/best.pt
python nesne_tespiti.py 0 --model modeller/best.pt --guven 0.4
```
