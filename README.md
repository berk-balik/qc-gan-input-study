# QC-GAN Tiny modelinin zamansal log-genlik farkına duyarlılığı

Yamauchi ve arkadaşlarının Interspeech 2026 bildirisindeki QC-GAN Tiny modelinin ilk giriş kanalını VoiceBank+DEMAND üzerinde inceliyoruz. Time, ardışık zaman çerçevelerinin log-genlik farkını kullanır. Zero bu kanalı sıfırlar. Freq komşu frekans kutularının log-genlik farkını kullanır. Diğer üç kanal sabit kalır.

## İki deney, aynı 824 test kaydı

1. **Aşama 1 · Sabit ağırlıklar** — Yayımlanan üretici ağırlıkları sabit tutularak üç giriş karşılaştırıldı. [Colab defteri](QC_GAN_Colab.ipynb) · [İki aşamalı ses demosu](QC_GAN_Colab_Demo.ipynb) · [Sonuçlar](results/all_scores.csv)
2. **Aşama 2 · İnce ayar** — Aynı başlangıç ağırlıklarından üç ayrı üreticiye 1.000 kayıtla beşer epoch ince ayar uygulandı. 100 doğrulama kaydıyla her koşul için en iyi epoch seçildi. [Yöntem ve sonuçlar](fine_tuning/README.md) · [Eğitim defteri](fine_tuning/QC_GAN_Ek_Egitim_1000.ipynb) · [Ağırlıklar](fine_tuning/weights/) · [Karşılaştırma](fine_tuning/results/karsilastirma.csv)

İnce ayardan sonra üç girişte de ortalama STOI ve SI-SDR yükseldi, PESQ düştü. Time her iki deneyde de üç ölçütte en yüksek ortalamayı verdi. Ek deney yalnızca üreticiyi spektral kayıpla günceller. Test kümesi iki konuşmacı içerir.

Aşağıdaki yerel komutlar ve sonuçlar ilk deneye aittir. Ek deneyi tekrarlamak için [ince ayar talimatlarını](fine_tuning/README.md) izleyin.

## Karşılaştırmalı demo

Colab için [demo defterini](QC_GAN_Colab_Demo.ipynb) açın. Yerel kullanımda aşağıdaki kurulum ve `prepare.py` adımlarından sonra `python compare_demo.py` çalıştırın. Sekiz ses dosyası, spektrogramlar ve puanlar `demo_out/` klasörüne yazılır. Örnek p257_191 için GPU ve CPU arasında son basamaklarda fark olabilir.

`python verify_ft.py` 824 ortak kimliği, ağ ağırlıklarının SHA-256 özetlerini, dokuz eşleştirilmiş değişimi ve Holm testlerini kontrol eder. `demo.py` yalnızca ilk aşamanın komut satırı örneğidir.

## Hızlı başlangıç

Yerel kullanım için Python 3.12, pip, C derleyicisi ve internet bağlantısı gerekir. Boş bir sanal ortamda proje klasöründen çalıştırın.

```bash
python -m pip install -r requirements.txt
python prepare.py
python demo.py --id p257_191
python evaluate.py --limit 24 --out pilot
python summarize.py --expected 24 --out pilot
python evaluate.py --out run824
python summarize.py --out run824
```

Kod CUDA varsa kullanır. Linux'ta PESQ derlenirken clang bulunamazsa kurulu GCC için pip komutunun başına CC=gcc CXX=g++ ekleyin. Her yeni koşu için farklı çıktı dizini seçin. Aynı isimli parça dosyaları üzerine yazılır. Birden fazla CPU süreci için evaluate.py komutunu aynı dizine --parts 4 ile --part 0, 1, 2, 3 değerlerinin her biri için birer defa çalıştırın. Bellek kullanımı artar. `--skip K` ilk K kaydı atlar. Bu seçenek mevcut CSV dosyasına ekleme yapmaz. Önceki çıktıları korumak için ayrı bir klasör kullanın. Özeti yalnızca tüm parçalar tamamlandığında oluşturun.

## Deney

- prepare.py yazarların deposunu 03c29f98cdf2de6643d01be7489d2319e04e85af sürümünden ve yalnızca test bölümünü indirir. Veri ve ağırlıkların SHA-256 değerleri denetlenir.
- model.py üreticiyi yükler ve gürültülü sesi RMS ile ölçekler. 16 kHz, 400 örneklik Hann penceresi, 100 örnek kaydırma, 400 noktalı STFT ve 0,3 genlik sıkıştırması kullanır. Ters dönüşümden sonra ölçek geri alınır. Dikkat katmanında bellek için bağımsız yığınlar küçük gruplarda işlenir. Zaman dizisi kesilmez.
- Dört giriş kanalından son üçü log-genlik, faz kosinüsü ve faz sinüsüdür. İlk kanalda **time** ardışık zaman çerçevelerinin log-genlik farkı, **zero** sıfır, **freq** komşu frekans kutularının log-genlik farkıdır. İlk fark sınırda sıfırdır. **noisy** işlenmemiş gürültülü kayıttır.
- evaluate.py sabit tohumla (2026) karıştırılmış temiz ve gürültülü kayıt çiftlerini tam uzunlukta işler. İlk iki örneğin seslerini saklar. PESQ-WB (16 kHz) ve klasik STOI değerleri temiz referansa göre hesaplanır. Her iki ölçütte yüksek değer daha iyidir.
- summarize.py kayıt sayısını ve benzersizliği kontrol eder. scores.csv kayıt bazında puanları, means.csv genel ve konuşmacı bazında aritmetik ortalamaları, paired.csv aynı kayıttaki farkların ortalama ve medyanını verir. wins ilk koşulun daha yüksek olduğu kayıt sayısıdır. spectrogram.png ortak renk ölçeği kullanır.
- Testte değiştirilen özellik, eğitimde görülen dağılımdan sapar. İlk aşama sabit ağırlıklara duyarlılığı ölçer. İkinci aşama, aynı ön eğitimden başlayan üreticileri karşılaştırır. İki test konuşmacısından daha geniş bir topluluğa genelleme sınırlıdır.

## Kaynak ve kapsam

- [Bildiri](https://doi.org/10.21437/Interspeech.2026-889), S. Yamauchi, H. Tamori, M. Sakai, Y. Yamano ve T. Nitta, Interspeech 2026, s. 5156–5165. Özellikle Denklem 19–20 ve Tablo 2, 4.
- [QC-GAN kodu ve ağırlıkları](https://github.com/asahi-research/QC-GAN) yazarlara aittir. Bu projenin katkısı kontrollü kanal değişimi, kayıt bazında eşleştirilmiş değerlendirme ve sonuç analizidir.
- [VoiceBank+DEMAND 16 kHz](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k), C. Valentini-Botinhao ve arkadaşlarının veri setinin JacobLinCool tarafından sunulan kopyası, CC BY 4.0. Örnek seslerde clean ve noisy kaynak, diğerleri model çıktılarıdır.
- Paket test veritabanının tamamını veya yazarların model dosyalarını içermez. Bunlar çalıştırma sırasında indirilir. Paylaşmadan önce kullandığınız kaynakların lisans ve atıf koşullarını inceleyin.

## İlk aşamanın test sonuçları

Google Colab, NVIDIA Tesla T4, PyTorch 2.14.1+cu130. Tek süreçte 824 benzersiz test kaydı işlendi. Özgün girişin RTF değeri 0,1052.

|Koşul|PESQ-WB|STOI|
|---|---:|---:|
|Gürültülü|1,9707|0,9210|
|Zaman farkı|3,2468|0,9392|
|Sıfır kanal|3,1773|0,9298|
|Frekans farkı|3,1949|0,9290|

Özgün zaman farkı, frekans farkına göre 824 kaydın 515'inde PESQ, 745'inde STOI açısından daha iyi sonuç verdi. Zaman farkı kanalını sıfırlamak ortalama PESQ değerini 0,0695, STOI değerini 0,0094 azalttı. Gürültülü girişe göre özgün model 823 kayıtta PESQ, 669 kayıtta STOI artışı sağladı. İki metrik her kayıtta birlikte yükselmedi.

Bildirideki Tiny sonuçları 3,23 PESQ ve 0,94 STOI olarak raporlanmıştır. Buradaki değerler yayımlanan ağırlıklarla bağımsız olarak ölçüldü. Tek kayıtlık demoda kullanılan p257_191 örneğinde frekans farkı PESQ bakımından özgün girdiyi geçer. Tek bir örnekten genel sıralama çıkarılamaz.

## Genişletilmiş değerlendirme

Bu komut sonuç klasöründeki özet ve grafikleri yeniden yazar. Hazır sonuçların özetini yeniden üretmek için paket dizininde şu komut yeterlidir. Edinburgh test etiketleri analysis.py içinde yer alır.

```bash
python analysis.py --out results
```

Modeli baştan çalıştırmak için yukarıdaki kurulum, prepare.py, evaluate.py ve summarize.py adımlarından sonra aynı çıktı dizininde devam edin.

```bash
python extend.py --out run824
python analysis.py --out run824
```

Pilot için iki komuta sırasıyla `--limit 24` ve `--expected 24` ekleyip `--out pilot` kullanın. extend.py tamamlanan kayıtları atlar. Yeni süre ölçümleri için yeni klasör kullanın.

- all_scores.csv her dosyanın üç metriğini, ortamını, etiket SNR değerini, süresini ve RTF değerlerini içerir. snr_db resmi etikettir. waveform_snr_db tam dalga biçimi enerjilerinden elde edilen kontrol değeridir. Gruplama yalnızca resmi etiketlere dayanır.
- groups.csv genel, konuşmacı, ortam ve SNR ortalamalarını verir. snr.pdf ve snr.png aynı şeklin iki sürümüdür.
- tests.csv iki alternatif ile özgün girdi arasında altı çift yönlü tam işaret testi içerir. Farklar özgün eksi alternatif olarak hesaplanır. Eşitlikler testten çıkarılır. Holm düzeltmesi altı testi birlikte ele alır. Test, pozitif fark olasılığını 0,5 ile karşılaştırır. İki konuşmacıdaki kayıtlar ilişkili olabileceğinden sonuçları keşifsel yorumlayın.
- rtf.csv için toplam süre / toplam ses süresi ve kayıt RTF dağılımının medyanı ile 95. yüzdeliği verilir. Süreler donanım ve eşzamanlı işlem yüküne bağlıdır. Bunlar akış gecikmesi ölçümü değildir.
- Etiket kaynağı C. Valentini-Botinhao, [Edinburgh DataShare](https://doi.org/10.7488/ds/2117), logfiles.zip içindeki log_testset.txt. SI-SDR için J. Le Roux ve arkadaşları, SDR -- Half-Baked or Well Done?, ICASSP 2019.

Tam sonuç paketinin kontrolü için python verify.py komutu kullanılabilir. Kod, iki ses örneğinin SI-SDR değerlerini korelasyon üzerinden bağımsız olarak yeniden hesaplar. Ayrıca giriş kanallarını, kayıt eşleşmesini ve işlem sürelerini sınar.

gains.csv her SNR için zaman farkı ile gürültülü giriş arasındaki ortalama farkı ve PESQ artarken SI-SDR değeri azalan kayıt sayısını gösterir.
