# MEG Sinyallerinden Dinlenen Kelimenin Çözümlenmesi

**Decoding Perceived Words from MEG Signals: A Subject-Adaptive and Data-Efficient Deep Learning Framework**

Bu repo, "MEG Sinyallerinden Dinlenen Kelimenin Çözümlenmesi: Kişiye Uyarlanabilir ve Veri Verimliliği Odaklı Bir Derin Öğrenme Yaklaşımı" adlı araştırma projesinin kodlarını ve sonuç tablolarını içerir.

Projede, katılımcıların sesli kitap dinlerken kaydedilen MEG (manyetoensefalografi) sinyallerinden, 50 kelimelik bir sözlük içinde hangi kelimeyi duyduklarını tahmin eden derin öğrenme modelleri geliştirilmektedir. Modeller derin kayıtlı tek bir katılımcıda (subj0) eğitilip yeni katılımcılara birkaç dakikalık veriyle uyarlanmakta; başarının beyin sinyalinden mi, kelime zamanlamasından mı geldiği kontrollü deneylerle sınanmaktadır.

## Proje durumu

| İş paketi | Konu | Durum |
|---|---|---|
| İP-1 | Veri erişimi, veri hattı ve sızıntı denetimi | ✅ Tamamlandı |
| İP-2 | Referans modeller (M0, M1) ve zamanlama kontrolleri | ✅ Tamamlandı |
| İP-3 | CNN–Transformer hibrit modeli (M2, E5) | ✅ Tamamlandı |
| İP-4 | Kişiye uyarlanabilir model ve ayar seçimi (M3) | — |
| İP-5 | Az veriyle uyarlama ve mimari karşılaştırma deneyleri | — |
| İP-6 | Ablasyon, istatistik ve maliyet analizi | — |

## Repo yapısı

```
meg-word-decoding/
├── README.md
├── requirements.txt      # İP-1'in çalıştırıldığı kütüphane sürümleri
├── .gitignore            # büyük veri dosyalarının repoya eklenmesini engeller
├── notebooks/
│   ├── ip1_veri_hatti.ipynb
│   ├── ip2_referans_modelleer.ipynb
│   ├── ip3_uzun_pencere_veri.ipynb   # İP-3: sürekli sinyal arşivi (CPU)
│   └── ip3_hibrit_model.ipynb        # İP-3: M2/E5, pencere seçimi, kaynak eğitimler (GPU)
├── results/
│   ├── ip1/              # İP-1'in küçük sonuç tabloları
│   ├── ip2/              # İP-2'nin özet sonuç tabloları (CSV)
│   └── ip3/              # İP-3'ün seçim kayıtları ve sonuç tabloları (CSV/JSON)
├── configs/              # İP-2'den itibaren deney yapılandırmaları
└── src/                  # İP-2'den itibaren ortak kod
```

## Veri

Çalışmada açık erişimli **LibriBrain100** veri seti kullanılmaktadır (Mantegna vd., 2026). Veri, veri setiyle birlikte yayımlanan `pnpl` kütüphanesi aracılığıyla Hugging Face'ten indirilir.

**Ham veri ve büyük ara dosyalar bu repoda bulunmaz.** Veri setinin lisans koşulları gereği ham MEG verisi paylaşılmaz; pencere arşivi gibi büyük dosyalar (~28 GB) da Git için uygun değildir. Bu dosyalar ekibin ortak Google Drive klasöründe (`MyDrive/MEG_2209A`) tutulur. Klasördeki dosyaların açıklaması repodaki DATA.md dosyasındadır.

| Nerede | Ne |
|---|---|
| Bu repo | Kod, not defterleri, küçük sonuç tabloları, belgeler |
| Ortak Drive klasörü | Pencere arşivi, pencere listesi (manifest), ara dosyalar, model ağırlıkları |
| Hugging Face (LibriBrain100) | Ham MEG kayıtları ve kelime olay dosyaları |

### Kullanılan veri sürümü

Sonuçların yeniden üretilebilmesi için tüm indirmeler aşağıdaki commit'lere sabitlenmiştir:

| Hugging Face deposu | Commit |
|---|---|
| `pnpl/LibriBrain` | `5a7c332b34fc7be329c4df3e527a41f67bfd878f` |
| `pnpl/LibriBrain2` | `78443d024480c66bf340073c69bef50af8d1d335` |

## Çalışma ortamı

Tüm adımlar Google Colab'da çalıştırılır.

- **Çalışma zamanı:** Tesla T4 GPU
- **Python:** 3.13
- **Temel kütüphane:** `pnpl==0.2.0`; diğer sürümler `requirements.txt` dosyasında
- **Depolama:** Ortak Google Drive klasörü (not defterlerinde `USE_DRIVE = True`)

Hugging Face erişim anahtarı isteğe bağlıdır. Uzun indirmelerde `HTTP 503` hataları görülürse, Colab'ın *Gizli anahtarlar* bölümüne `HF_TOKEN` adıyla bir okuma anahtarı eklenebilir. Anahtarlar ve diğer gizli bilgiler repoya eklenmez.

## İP-1'i çalıştırma

1. `notebooks/ip1_veri_hatti.ipynb` dosyasını Colab'da açın.
2. *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU* seçin.
3. *Çalışma zamanı → Tümünü çalıştır* deyin. Drive izin ekranında ortak klasörün sahibi olan hesabı seçin.
4. Bölüm 10'daki kontrol listesinde dört maddenin hepsi `True` olmalıdır.

Not defteri kaldığı yerden devam eder: Drive'daki ara dosyalar mevcutsa uzun adımlar (başlık okuma, pencere arşivi) atlanır. Sıfırdan çalıştırmada ~85–90 GB ham veri indirilir ve işlem birkaç saat sürer.

> **Önemli:** Bölüm 8'i (pencere arşivi) aynı anda yalnızca bir kişi çalıştırmalıdır. Paylaşılan Drive klasörüne yazılan dosyalar, yazan kişinin Drive kotasından düşer.

## İP-1 sonuçları

Sonuç tabloları: `results/ip1/`.

- **Veri erişimi:** subj0'ın 162 kaydının tamamına erişildi (156 eğitim, 3 doğrulama, 3 test); eğitimde 50 kelimelik sözlüğe ait 307.329 pencere var. Hedef katılımcıların verisi kademeli yayımlandığı için öneride tanımlanan B planı (R2) uygulandı.
- **Katılımcı rolleri** (tohum 2209):
  - Değerlendirme: subj1–12 (hipotez testleri)
  - Geliştirme: subj13, 14, 15, 16, 17, 19, 20, 22 (uyarlama ayarlarının seçimi)
  - Betimsel: subj18, 21 (A1–A2) ve subj23–28, 30–32 (A1)
  - Dışlanan: subj29 (kelime zamanları sistematik olarak tutarsız)
- **Uyarlama verisi** 11. oturumdan, iç içe üç düzeyde: A1 = 5 dk, A2 = 10 dk, A3 = oturumun tamamı.
- **Sızıntı denetimi:** 8 otomatik testin hepsi geçti.
- **Veri kalitesi:** NaN, Inf veya düz kanal yok. subj0'ın 7 kaydında tek noktalı zaman hataları temizlendi; işaretlenen 60 aykırı kanal incelendi, hiçbiri çıkarılmadı.
- **Ön ölçüm:** Kaynak eğitimde darboğaz veri okuma (15–20 dk/epoch; hesaplama 0,2–0,3 dk/epoch). İP-2'nin ilk işi hızlı bir veri yükleyicidir.

Öneriden sapmalar ve gerekçeleri `results/ip1/deviations.csv` dosyasındadır.

### `results/ip1/` içeriği

| Dosya | İçerik |
|---|---|
| `run_info.json` | Çalıştırma tarihi, kütüphane sürümleri, veri sürümü, tohum |
| `data_access.csv` | Her kayıt için süre, pencere sayısı, görülen sınıf sayısı |
| `class_frequencies.csv` | 50 kelimenin bölümlere göre sayısı |
| `participant_roles.json` | Katılımcı grupları ve dışlama gerekçeleri |
| `adaptation_subsets.csv` | A1–A3 düzeylerinin gerçek süre ve pencere sayıları |
| `event_integrity.csv`, `timing_conflicts.csv` | Kelime zamanlarının denetimi |
| `quality_report.csv`, `outlier_channels.csv` | Sinyal kalitesi ve aykırı kanallar |
| `leakage_tests.csv` | Sekiz sızıntı testinin sonuçları |
| `normalization_subj0_train.npz` | Yalnız kaynak eğitim kayıtlarından hesaplanan kanal ortalaması ve standart sapması (pT, pT/cm) |
| `benchmark.json` | Koşu süresi ve bellek ön ölçümü |
| `deviations.csv` | Öneriden sapmalar ve gerekçeleri |
| `role_map.png`, `event_timing_drift.png` | Şekiller |

## İP-2'yi çalıştırma

1. `notebooks/ip2_referans_modelleer.ipynb` dosyasını Colab'da açın.
2. *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU* seçin.
3. Bölüm 1 ve Bölüm 2 hücrelerini çalıştırarak İP-1 doğrulamasını yapın ve pencere arşivini yerel SSD'ye (`/content/windows_500ms_local`) önbellekleyin.
4. `M0` ve `M1` modelleri önceden eğitilip ağırlıkları Drive'a (`MEG_2209A/ip2/m1_best.pt`) kaydedildiği için yeniden eğitim gerekmez; değerlendirme ve denetim bölümleri (Bölüm 6–10) doğrudan bu kontrol noktasını yükler.

## İP-2 sonuçları

Özet sonuç tabloları: `results/ip2/` (ayrıntılı JSON çıktıları ve model ağırlıkları ortak Drive klasöründeki `MEG_2209A/ip2/` dizinindedir).

- **Hızlı veri yükleyici (`ChunkedMEGDataset`):** Yerel SSD önbellekleme, bellek eşlemeli (`mmap`) blok okuma (`chunk_size=2048`) ve sınırlı karıştırma tamponu (`buffer_size=4096`) ile `src_train` kümesindeki 307.329 pencerenin tek epoch okuma süresi **220,22 sn (3,67 dk)** ve okuma hızı **1.396 pencere/sn** olarak ölçüldü (İP-1'deki 260 pencere/sn hıza göre **5,4x** hızlanma).
- **Sınıf dengesizliği ve kayıp fonksiyonu:** `src_train` kümesinde en sık ve en nadir sınıflar arasında **121,24x** dengesizlik tespit edildi; ters karekök frekans ağırlıklı `CrossEntropyLoss` seçildi ve temel değerlendirme ölçütü olarak `BAcc@10` kullanıldı.
- **Referans modeller (`src_test`):**
  - **M0 (`M0_LinearMean`):** `BAcc@10 = 0,2000`, `Top-1 Accuracy = 0,1503`, `Macro-F1 = 0,0052`
  - **M1 (`M1_TemporalCNN`):** 27 epoch sonunda (erken durdurma, en iyi doğrulama 22. epoch) `BAcc@10 = 0,2649`, `Top-1 Accuracy = 0,1380`, `Macro-F1 = 0,0162` elde edilerek `M0` tabanının belirgin biçimde üzerine çıkıldı.
- **Gürültü girdisi kontrolü:** `M1` modeline gerçek MEG pencereleri yerine standart Gauss gürültüsü (`torch.randn_like`) verildiğinde `BAcc@10` değeri `0,2649`'dan `0,2025`'e, `Top-1 Accuracy` ise `0,1380`'den `0,0269`'a (%80,5 bağıl düşüş) geriledi.
- **Zamanlama kontrolleri:** Orijinal pencerelere (`0,2649` BAcc@10) kıyasla `time_reverse` (`0,2394`), `time_permute` (`0,2365`) ve `circular_shift_half` (`0,2434`) bozulmalarında `0,0215`–`0,0284` BAcc@10 düşüş gözlendi.
- **Etiket karıştırma birim testleri:** Orijinal etiket hizalaması (`0,2649` BAcc@10), karıştırılmış etiket ortalaması (`0,2030`) ve uniform rastgele etiketlerden (`0,2011` BAcc@10, `0,0231` Top-1) yüksek sonuç vererek birim testleri geçti.
- **Süre gruplu analiz (`N=2681`):** `kisa_sure` grubunda (`N=1004`, ort. `0,0837` sn) `0,3698` BAcc@10 ve `0,2062` Top-1 elde edilirken; `orta_sure` (`0,2964` BAcc@10) ve `uzun_sure` (`0,2428` BAcc@10, `0,0696` Top-1) gruplarına doğru başarım geriledi.

### `results/ip2/` içeriği

| Dosya | İçerik |
|---|---|
| `ip2_bolum1_run_info.csv` | Çalışma ortamı, tohum ve sınıf dengesizliği özeti |
| `ip2_bolum2_dataloader_benchmark.csv` | Hızlı veri yükleyici epoch okuma süresi ve hızlanma ölçümü |
| `ip2_bolum3_loss_selection.csv` | Kayıp fonksiyonu seçenekleri ve sınıf dengesizliği bilgileri |
| `ip2_bolum4_5_models_summary.csv` | `M0` ve `M1` modellerinin `src_test` başarı karşılaştırması |
| `ip2_bolum6_noise_control.csv` | Gerçek MEG ve Gauss gürültüsü girdisi karşılaştırma sonuçları |
| `ip2_bolum7_timing_control.csv` | Zaman ekseni ters çevirme, karıştırma ve kaydırma kontrol sonuçları |
| `ip2_bolum8_shuffle_tests.csv` | Orijinal, karıştırılmış ve uniform rastgele etiket birim testleri |
| `ip2_bolum9_duration_grouped.csv` | Kelime/olay süresi gruplarına (`kisa_sure`, `orta_sure`, `uzun_sure`) göre doğruluk analizi |

## İP-3'ü çalıştırma

İP-3 iki not defterinden oluşur. Model ağırlıkları ve koşu kayıtları Drive'daki `MEG_2209A/ip3/` klasöründedir (bkz. DATA.md); tamamlanmış koşular yeniden eğitilmez, kayıttan okunur.

1. **`notebooks/ip3_uzun_pencere_veri.ipynb`** (CPU yeterli): subj0'ın kayıtlarını bir kez indirip kesilmemiş sürekli sinyal olarak `ip3/continuous_pT/` klasörüne yazar (162 kayıt, 86,6 saat, ~48 GB). Bu arşivden kesilen 500 ms pencerelerin İP-1 arşiviyle bit düzeyinde aynı olduğu doğrulanır. Arşiv Drive'da hazır olduğu için yeniden çalıştırmak gerekmez.
2. **`notebooks/ip3_hibrit_model.ipynb`** (L4 veya T4 GPU): *Çalışma zamanı → Tümünü çalıştır*. Bölüm 1 arşivi Colab'ın yerel diskine kopyalar (20–25 dk). Yalnız analiz için (eğitim yok) Bölüm 1'in başındaki `ONLY_EVAL_DATA` değerini `True` yapın; yalnız doğrulama ve test kayıtları kopyalanır (~2 dk).

Oturum koparsa *Tümünü çalıştır* yeterlidir: her koşu her epoch sonunda kayıt alır, tamamlanmış koşular atlanır, yarım kalan koşu son epoch'tan devam eder.

## İP-3 sonuçları

Sonuç tabloları ve seçim kayıtları: `results/ip3/`. Bütün seçimler subj0'ın doğrulama oturumunda yapıldı; test sonuçları başvuruya göre subj0 için betimseldir.

- **Veri hattı:** Yeni veri yükleyiciyle İP-2'nin M1 sonucu birebir yeniden üretildi (`BAcc@10 = 0,2649`).
- **Modeller:** M1 110.258, E5 449.794, M2 450.098 parametre. E5–M2 farkı %0,068 (başvuru sınırı %5). M2'de konum bilgisi parametresiz sinüzoidal kodlamayla verildi; böylece eşleştirme her pencere uzunluğunda geçerli kaldı.
- **İP-4 için adaptör yuvaları:** M2'nin her Transformer kodlayıcı katmanında iki boş adaptör yuvası var (dikkat ve ileri besleme alt katmanı çıktısından sonra; Houlsby ve ark., 2019 düzeni). Yuvalar `nn.Identity` olduğu için parametre sayısı (450.098), ağırlık dosyaları ve çıktılar değişmedi. `attach_adapters(make_adapter)` yuvalara adaptör takar, `freeze_backbone()` omurgayı dondurup yalnızca adaptörleri eğitime açar. İP-3'te hiçbir eğitimde adaptör kullanılmadı; yuvalar sonradan eklendi ve eski ağırlıklarla birebir uyumlu: seed2209 ağırlığı yeni sınıfla test BAcc@10 = 0,3078 verdi (kayıtlı sonuçla aynı; 2.681 pencerenin tamamında ilk-10 tahmin kümesi aynı; defterde Bölüm 10).
- **Yalnız zamanlama referansı:** MEG kullanmadan, yalnız kelime süresi ve komşu kelimelere uzaklıkla doğrulamada `BAcc@10 = 0,54`.
- **Pencere seçimi (3 tohum, doğrulama):** M2 500 ms 0,297 · 1000 ms 0,323 · 1500 ms 0,334. Önceden yazılan kurala göre **1500 ms** seçildi; karar süre grubu içi karıştırma kontrolüyle doğrulandı (net kazanç +0,042 ve +0,0016). M1 ve E5 1500 ms'de şans düzeyine indi.
- **Hiperparametre araması (1500 ms, eşit bütçe):** 7 ayar (A0–A6); üç model için de **A5** seçildi (lr 1e-4, 2 epoch ısınma + kosinüs azaltma, erken durdurma en az 20 epoch'tan sonra).
- **Kaynak eğitimler (1500 ms, A5, 5 tohum, `src_test`):**
  - M2 `BAcc@10 = 0,316` (%95 GA 0,300–0,338) · E5 0,210 · M1 0,207 · M2_shuf 0,199
  - Eşleştirilmiş farklar: M2−E5 **+0,107** (0,089–0,126) · M2−M1 +0,109 · M2−M2_shuf +0,117
  - Tek pencere gecikmesi: M2 1,98 ms · M1/E5 0,75 ms
- **Gürültü girdisi kontrolü:** M1 0,201 · E5 0,200 · M2 0,200; üç güven aralığı da şans düzeyini (0,20) içeriyor.
- **Süre grupları (beş grup):** M2 her grupta grubun temel düzeyinin (M2_shuf) 0,05–0,15 üzerinde; M1 ve E5 temel düzeye yakın.
- **Ek karşılaştırma, 500 ms (A0, 3 tohum, betimsel):** M2 0,327 · M1 0,268 · E5 0,263; M2−E5 +0,064 (0,041–0,082). 1500 ms'nin 500 ms'ye üstünlüğü testte görülmedi; pencere kararı doğrulama verisiyle verildiği için değiştirilmedi.

Öneriden sapmalar ve gerekçeleri `results/ip3/deviations.csv` dosyasındadır (6 kayıt: `min_epochs`, `window_rule_condition3`, `window_confirm_shuffle`, `hparam_extension`, `r3_five_seeds`, `supplementary_500ms`).

### `results/ip3/` içeriği

| Dosya | İçerik |
|---|---|
| `run_info.json` | Çalıştırma ortamı, kütüphane sürümleri, veri sürümü, tohum |
| `m1_reproduction.json` | İP-2 M1 sonucunun yeni veri hattıyla yeniden üretimi |
| `model_configs.json`, `model_benchmark.csv` | Mimari yapılandırmalar, parametre sayıları; süre, bellek ve gecikme ön ölçümü |
| `deviations.csv` | Öneriden sapmalar ve gerekçeleri |
| `window_selection/` | Yalnız zamanlama referansı, pencere koşuları, pencere kararı (`window_decision.json`) ve karıştırma doğrulaması (`window_confirm.json`) |
| `hparam_search/` | Denenen ayarlar ve her modelin seçilen ayarı (`selected_configs.json`) |
| `final/ip3_summary.csv` | Kaynak eğitim sonuçları: model başına test/doğrulama BAcc@10, güven aralığı, Top-1, Macro-F1, gecikme |
| `final/ip3_paired_differences.csv` | Eşleştirilmiş farklar ve bootstrap güven aralıkları |
| `final/ip3_duration_groups.csv` | Beş süre grubunda test BAcc@10 |
| `final/ip3_noise_control.csv` | Gürültü girdisi kontrolü |
| `final/ip3_supplementary_500ms*.csv` | 500 ms ek karşılaştırma |
| `final/final_config.json`, `final/final_summary.json` | Son eğitim yapılandırması ve özet |
| `runs/<aşama>/w<pencere>/seed<tohum>/` | Her koşunun `results.json` ve `history.csv` dosyaları (model ağırlıkları ve test logitleri Drive'dadır) |

## Çalışma kuralları

Bu kurallar sonuçların geçerliliği için zorunludur:

1. **İP-1'in çıktıları salt okunurdur.** Sonraki iş paketleri İP-1'i yeniden çalıştırmaz, çıktılarını okur. İP-1'de bir değişiklik gerekirse mevcut dosyaların üzerine yazılmaz; yeni bir sürüm klasörü (`ip1_v2`) üretilir.
2. **Değerlendirme katılımcılarının 12. oturumu (`eval_test`) yalnızca nihai test için kullanılır.** Hiçbir ayar, erken durdurma veya model seçimi bu veriyle yapılmaz.
3. **Normalizasyon ve süre grupları yalnızca kaynak eğitim verisinden (`src_train`) hesaplanır.**
4. **PNPL'nin otomatik standardizasyonu (`standardize=True`) ve `WordClassification` etiketleri kullanılmaz.** Standardizasyon verilen tüm kayıtlar üzerinden hesaplandığı için sızıntıya yol açar; etiketler 50 kelimelik sözlüğe göre değil, tüm kelimelere göre atanır.
5. **Her deneyin yapılandırması, tohumu, veri sürümü ve sonucu repoda kayıt altına alınır.

## Atıf

Veri seti:

> Mantegna, F., Jayalath, D., Elvers, G., Kim, T., Ballyk, B., Fung, A., Cho, S., Kwon, T., Kurth, L., Özdogan, M., Landau, G., Somaiya, P., Voets, N., Woolrich, M., & Parker Jones, O. (2026). LibriBrain100: One hundred hours of broad and deep MEG data for neural speech decoding at scale. arXiv preprint.

## Ekip


## Lisans

<!-- Proje sonunda kodun yayımlanacağı açık kaynak lisansı buraya eklenecektir. Veri setinin kendi lisans koşulları ayrıca geçerlidir. -->
