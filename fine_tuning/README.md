# QC-GAN Tiny ek ince ayar deneyi

Rapor, ağırlıkların sabit tutulduğu ilk deneyi anlatır. Bu klasör rapor tamamlandıktan sonra yapılan ikinci deneyi içerir.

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

Hazır sonuçlar için [karşılaştırma](results/karsilastirma.csv), [kayıt bazlı sonuçlar](results/kayit_bazinda.csv) ve [kayıp grafiği](results/loss.png) dosyalarına bakın. weights klasörü yalnızca üreticinin PyTorch state_dict dosyalarını içerir. Bu dosyalar özgün best.pt paketinden farklı olarak doğrudan net.load_state_dict ile yüklenir.
