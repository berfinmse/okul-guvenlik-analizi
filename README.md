# Okul Girişi Güvenlik Analizi (Prototip)

> **Bu sistem karar vermez, yalnızca insan kontrolüne yönlendiren risk işareti üretir.**

Görüntü işleme dersi için geliştirilen bu prototip, okul girişindeki kamera görüntüsünü
(fotoğraf, video veya webcam) işler. Amaç bir güvenlik görevlisinin dikkatini gerekli
anlara çekmektir. Son karar her zaman bir insana aittir.

## Amaç

1. Gizlilik için görüntüdeki tüm yüzleri bulanıklaştırmak.
2. Görünen kesici alet ve silah benzeri nesneleri tespit etmek.
3. Poz tahmini ile alışılmadık kol duruşunu fark etmek *(geliştiriliyor)*.
4. Bir risk işareti oluştuğunda kareye **"İnsan kontrolü önerilir"** yazıp kareyi kaydetmek *(geliştiriliyor)*.

## Kurulum

Python 3.10 veya üstü gerekir (Windows, macOS, Linux).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

MediaPipe model dosyaları ilk çalıştırmada Google'ın resmi deposundan `modeller/`
klasörüne kendiliğinden indirilir (internet bağlantısı gerekir).

Uzaktaki küçük yüzler için kare ayrıca parçalara bölünüp taranır. Parçalı tarama kameraya
uzatılmış bir eli yüz sanabileceği için, yalnızca parçalarda bulunan düşük skorlu adaylar
MediaPipe el algılayıcısıyla kontrol edilir; adayın büyük kısmı el ise yüz sayılmaz.

## Kullanım

### Yüz bulanıklaştırma

```bash
python yuz_bulaniklastir.py ornek.jpg              # fotoğraf
python yuz_bulaniklastir.py video.mp4 --kaydet     # video, çıktı ornek_ciktilar/ içine
python yuz_bulaniklastir.py 0                      # webcam (ESC ile çıkış)
```

| Argüman      | Açıklama                                           |
|--------------|----------------------------------------------------|
| `girdi`      | Görsel yolu, video yolu veya webcam için `0`       |
| `--kaydet`   | Sonucu `ornek_ciktilar/` klasörüne kaydeder        |
| `--gosterme` | Pencere açmaz (sunucu veya otomatik test için)     |
| `--guven`    | Yüz tespiti güven eşiği (varsayılan 0.6)           |

### Kesici alet / silah benzeri nesne tespiti

Varsayılan olarak COCO veri setinde ön eğitimli `yolov8n.pt` kullanılır (ilk çalıştırmada
`modeller/` klasörüne indirilir) ve yalnızca `knife` ve `scissors` sınıfları dikkate alınır.
COCO'da silah sınıfı yoktur. Silah benzeri nesneler için iki seçenek vardır:

- `--model dunya`: Ultralytics'in **YOLO-World** modeli (açık sözcük dağarcıklı YOLOv8).
  Eğitim gerektirmeden "gun", "pistol", "toy gun", "knife", "scissors" metinleriyle arar.
  İlk kullanımda Ultralytics `clip` paketini kurar ve CLIP ağırlıklarını (~340 MB) indirir.
- `--model dunya-buyuk`: Büyük YOLO-World (`yolov8x-worldv2`, ~140 MB). Belirgin biçimde daha isabetli ama
  CPU'da görsel başına ~6 sn sürer. Fotoğraflarda `dunya` seçilince otomatik olarak bu model ve
  1280 piksel girdi kullanılır.
- [egitim_colab.md](egitim_colab.md) rehberiyle ince ayar yapılmış bir model: `--model modeller/best.pt`

```bash
python nesne_tespiti.py ornek.jpg
python nesne_tespiti.py video.mp4 --kaydet --guven 0.3
python nesne_tespiti.py 0 --model dunya
python nesne_tespiti.py 0 --model modeller/best.pt
```

| Argüman      | Açıklama                                              |
|--------------|-------------------------------------------------------|
| `--model`    | `dunya` ya da eğitilmiş model yolu (varsayılan: COCO `yolov8n.pt`) |
| `--guven`    | Güven eşiği (varsayılan: COCO 0.35, YOLO-World 0.15)  |
| `--boyut`    | YOLO girdi boyutu (varsayılan 640; uzak nesneler için 960/1280, daha yavaş) |

Video ve webcam'de tek karelik titremeler uyarıya dönüşmesin diye **zamansal teyit**
uygulanır: son 5 taramanın en az 3'ünde tespit varsa risk işareti onaylanır. Onaylanan
uyarı, nesne bir an görünmez olsa bile **3 saniye** sürer ve son görülen kutu "(son
görülme)" notuyla ekranda kalır. Teyit bekleyen tespitler sarı, onaylananlar turuncu
kutuyla gösterilir. Webcam ayrı bir iş parçacığında okunur (`ortak.CanliKamera`); analiz
yavaş olsa da görüntü geriden gelmez.

Silah benzeri nesne, kesici alet ve makas **aynı** risk işaretini üretir; kategori seçmek
gerekmez. Tür etiketi yalnızca bilgi içindir.

YOLO-World'ün oyuncaklarda verdiği skorlar düşüktür (genellikle %10–30). Kalıcı çözüm, kendi
oyuncaklarınızla ince ayardır. `veri_topla.py` webcam'den yüzleri bulanık kareler toplar.
Ardından egitim_colab.md'deki "Seçenek C" adımları izlenir ve hazır not defteri
`egitim_colab.ipynb` Colab'a yüklenip hücreleri sırayla çalıştırılır:

```bash
python veri_topla.py --sinif oyuncak_silah --adet 200
python veri_topla.py --sinif negatif --adet 120
```

**Test verisi:** Gerçek silah veya keskin alet görüntüsü kullanılmaz. Testler yalnızca
oyuncak, plastik veya maket nesnelerle yapılır.

## Gizlilik notu

Yüzler işlenen her karede bulanıklaştırılır. Test için yalnızca izin alınmış kişilerin
görüntüleri kullanılmalıdır.
