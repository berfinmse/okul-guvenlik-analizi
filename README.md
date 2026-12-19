# Okul Girişi Güvenlik Analizi (Prototip)

> **Bu sistem karar vermez, yalnızca insan kontrolüne yönlendiren risk işareti üretir.**

Görüntü işleme dersi için geliştirilen bu prototip, okul girişindeki kamera görüntüsünü
(fotoğraf, video veya webcam) işler. Amaç bir güvenlik görevlisinin dikkatini gerekli
anlara çekmektir. Son karar her zaman bir insana aittir.

## Amaç

1. Gizlilik için görüntüdeki tüm yüzleri bulanıklaştırmak.
2. Görünen kesici alet ve silah benzeri nesneleri tespit etmek *(geliştiriliyor)*.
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

## Gizlilik notu

Yüzler işlenen her karede bulanıklaştırılır. Test için yalnızca izin alınmış kişilerin
görüntüleri kullanılmalıdır.
