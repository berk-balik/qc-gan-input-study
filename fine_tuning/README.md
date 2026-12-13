# QC-GAN Tiny ek ince ayar deneyi

Bu klasör rapordaki ikinci deneyin kodlarını ve sonuçlarını içerir. İlk aşamada sabit tutulan üretici ağırlıkları burada her giriş için ayrı ayrı güncellenir.

[QC-GAN](https://github.com/asahi-research/QC-GAN) üreticisinin aynı başlangıç ağırlıklarıyla üç ayrı koşul çalıştırıldı. Time zamansal farkı korur, Zero ilk kanalı sıfırlar, Freq frekans farkını kullanır. Diğer üç kanal aynıdır. Her koşulda [VoiceBank+DEMAND](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k) eğitim bölümünden aynı 1.000 çift kullanıldı. Ayrı iki konuşmacıdan 100 kayıt doğrulamaya ayrıldı. Ön eğitimde bu konuşmacılar görülmüş olabilir.

AdamW, öğrenme oranı 0,00001, yığın boyutu 2, beş epoch. Üretici sıkıştırılmış genlik ve kompleks spektrum hatalarıyla güncellendi. Ayırt edici ağ ve PESQ kaybı kullanılmadı. En düşük doğrulama kaybı üç koşulda da beşinci epoch'ta elde edildi.

## Aynı 824 test kaydında önce ve sonra

| Giriş | PESQ-WB | STOI | SI-SDR (dB) |
|---|---|---|---|
| Time | 3,24677 → 2,97150 | 0,93916 → 0,94157 | 10,22719 → 16,90186 |
| Zero | 3,17731 → 2,96539 | 0,92976 → 0,94045 | 9,93508 → 16,78414 |
| Freq | 3,19486 → 2,95037 | 0,92904 → 0,93940 | 9,97074 → 16,76485 |

Her koşulda ortalama STOI ve SI-SDR arttı, PESQ azaldı. Time üç ölçütte de en yüksek son ortalamayı verdi. İki test konuşmacısı ve tek başlangıç, sonuçların genellenmesini sınırlar.

## Tekrarlama

Defteri yeni bir Colab GPU oturumunda açıp tüm hücreleri çalıştırın ve Drive erişimini onaylayın. Veriler, orijinal ağırlıklar ve ilk deneyin puanları otomatik indirilir. Drive'daki QC_GAN/FT_1000_100_5_v1 klasöründe kayıt varsa eğitim oradan sürer. Bağımsız koşu için OUT klasör adını değiştirin.

Hazır sonuçlar için [karşılaştırma](results/karsilastirma.csv), [kayıt bazlı sonuçlar](results/kayit_bazinda.csv) ve [kayıp grafiği](results/loss.png) dosyalarına bakın. 

## Model dosyaları

- `weights/*_best.pt` seçilen üreticinin ağırlıklarını içerir. Üç koşulda da 5. epoch seçildi.
- `weights/*_last.pt` son epoch için ağ durumunu, AdamW durumunu ve eğitim geçmişini içerir. Eğitim defteri devam kayıtlarını Drive üzerindeki `OUT` klasöründe arar. Depodaki dosyaları kullanmak için aynı deney ayarlarıyla ilgili son kayıtları o klasöre kopyalayın. Beş epoch zaten tamamlandıysa defter bu eğitimi atlar.
- `results/split.json` kayıt kimliklerini ve deney ayarlarını içerir. `results/test.csv` her tahminin puanlarını ve kullanılan ağırlık dosyasının SHA-256 özetini içerir.

### Yeniden eğitmeden ağırlıkları yükleme

Ana dizinde bağımlılıkları kurup `python prepare.py` çalıştırdıktan sonra aşağıdaki Python kodu Freq üreticisini yükler. Diğer koşullar için `mode` değerini `time` veya `zero` olarak değiştirin. Ses işlerken `enhance` fonksiyonuna da aynı modu verin.

```python
import torch
from model import load_model, enhance

mode = "freq"
device = "cuda" if torch.cuda.is_available() else "cpu"
net = load_model("QC-GAN", device)
state = torch.load(f"fine_tuning/weights/{mode}_best.pt",
                   map_location="cpu", weights_only=True)
net.load_state_dict(state, strict=True)
net.eval()
# noisy: 16 kHz tek kanallı, bir boyutlu float32 ses dizisi
# enhanced = enhance(net, noisy, mode)
```
