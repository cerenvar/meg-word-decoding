# MEG Sinyallerinden Dinlenen Kelimenin Çözümlenmesi

*Decoding Perceived Words from MEG Signals: A Subject-Adaptive and Data-Efficient Deep Learning Framework*

Bu repo, *"MEG Sinyallerinden Dinlenen Kelimenin Çözümlenmesi: Kişiye Uyarlanabilir ve Veri Verimliliği Odaklı Bir Derin Öğrenme Yaklaşımı"* adlı araştırma projesinin kodlarını ve sonuç tablolarını içerir.

Projede, katılımcıların sesli kitap dinlerken kaydedilen MEG (manyetoensefalografi) sinyallerinden, 50 kelimelik bir sözlük içinde hangi kelimeyi duyduklarını tahmin eden derin öğrenme modelleri geliştirilmektedir. Modeller derin kayıtlı tek bir katılımcıda (`subj0`) eğitilip yeni katılımcılara birkaç dakikalık veriyle uyarlanmakta; başarının beyin sinyalinden mi, kelime zamanlamasından mı geldiği kontrollü deneylerle sınanmaktadır.

## Proje durumu

| İş paketi | Konu | Durum |
| :--- | :--- | :--- |
| İP-1 | Veri erişimi, veri hattı ve sızıntı denetimi | ✅ Tamamlandı |
| İP-2 | Referans modeller (M0, M1) ve zamanlama kontrolleri | ✅ Tamamlandı |
| İP-3 | CNN–Transformer hibrit modeli (M2, E5) | ✅ Tamamlandı |
| İP-4 | Kişiye uyarlanabilir model ve ayar seçimi (M3) | ✅ Tamamlandı |
| İP-5 | Az veriyle uyarlama ve mimari karşılaştırma deneyleri | ✅ Tamamlandı |
| İP-6 | Ablasyon, istatistik ve maliyet analizi | ✅ Tamamlandı |

meg-word-decoding/
├── README.md
├── DATA.md
├── requirements.txt      # İP-1'in çalıştırıldığı kütüphane sürümleri
├── .gitignore            # büyük veri dosyalarının repoya eklenmesini engeller
├── notebooks/
│   ├── ip1_veri_hatti.ipynb
│   ├── ip2_referans_modelleer.ipynb
│   ├── ip3_uzun_pencere_veri.ipynb           # İP-3: sürekli sinyal arşivi (CPU)
│   ├── ip3_hibrit_model.ipynb                # İP-3: M2/E5, pencere seçimi, kaynak eğitimler (GPU)
│   ├── ip4_uyarlama_ayar.ipynb               # İP-4: 1500 ms hedef veri, M3 Houlsby ve dev ayar seçimi (GPU)
│   ├── ip5_uyarlama_ve_mimari_deneyler.ipynb # İP-5: 12 eval uyarlama eğrisi, E1–E5 ve H1–H5 testleri (GPU)
│   └── ip6_ablasyon_hata_maliyet.ipynb       # İP-6: bağımsız doğrulama, ablasyon, derin hata ve maliyet analizi (GPU)
├── results/
│   ├── ip1/              # İP-1'in küçük sonuç tabloları
│   ├── ip2/              # İP-2'nin özet sonuç tabloları (CSV)
│   ├── ip3/              # İP-3'ün seçim kayıtları ve sonuç tabloları (CSV/JSON)
│   ├── ip4/              # İP-4'ün kilitli ayarları, dev arama/doğrulama tabloları ve grafiği
│   ├── ip5/              # İP-5'in 12 eval sonuç/hipotez tabloları, sapma kaydı ve rapor grafikleri
│   └── ip6/              # İP-6'nın doğrulama kayıtları, ablasyon/hata/maliyet tabloları ve grafikleri
├── configs/              # İP-2'den itibaren deney yapılandırmaları
└── src/                  # İP-2'den itibaren ortak kod

## Veri

Çalışmada açık erişimli LibriBrain100 veri seti kullanılmaktadır (Mantegna vd., 2026). Veri, veri setiyle birlikte yayımlanan `pnpl` kütüphanesi aracılığıyla Hugging Face'ten indirilir.

Ham veri ve büyük ara dosyalar bu repoda bulunmaz. Veri setinin lisans koşulları gereği ham MEG verisi paylaşılmaz; pencere arşivi gibi büyük dosyalar (~28 GB) da Git için uygun değildir. Bu dosyalar ekibin ortak Google Drive klasöründe (`MyDrive/MEG_2209A`) tutulur. Klasördeki dosyaların açıklaması repodaki `DATA.md` dosyasındadır.

| Nerede | Ne |
| :--- | :--- |
| Bu repo | Kod, not defterleri, küçük sonuç tabloları ve grafikleri (`results/ip1–ip6/`), belgeler |
| Ortak Drive klasörü | Pencere arşivi, pencere listesi (manifest), sürekli sinyaller (`ip3/`, `ip4/`), model ağırlıkları, İP-5 tahmin logitleri (`ip5/predictions/*.npz`) ve İP-6 çıktı yedekleri (`ip6/`) |
| Hugging Face (LibriBrain100) | Ham MEG kayıtları ve kelime olay dosyaları |

### Kullanılan veri sürümü

Sonuçların yeniden üretilebilmesi için tüm indirmeler aşağıdaki commit'lere sabitlenmiştir:

| Hugging Face deposu | Commit |
| :--- | :--- |
| `pnpl/LibriBrain` | `5a7c332b34fc7be329c4df3e527a41f67bfd878f` |
| `pnpl/LibriBrain2` | `78443d024480c66bf340073c69bef50af8d1d335` |

## Çalışma ortamı

Tüm adımlar Google Colab'da çalıştırılır.

- **Çalışma zamanı:** Tesla T4 GPU
- **Python:** 3.13
- **Temel kütüphane:** `pnpl==0.2.0`; diğer sürümler `requirements.txt` dosyasında
- **Depolama:** Ortak Google Drive klasörü (not defterlerinde `USE_DRIVE = True`)

Hugging Face erişim anahtarı isteğe bağlıdır. Uzun indirmelerde HTTP 503 hataları görülürse, Colab'ın *Gizli anahtarlar* bölümüne `HF_TOKEN` adıyla bir okuma anahtarı eklenebilir. Anahtarlar ve diğer gizli bilgiler repoya eklenmez.

## İP-1'i çalıştırma

1. `notebooks/ip1_veri_hatti.ipynb` dosyasını Colab'da açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
3. **Çalışma zamanı → Tümünü çalıştır** deyin. Drive izin ekranında ortak klasörün sahibi olan hesabı seçin.
4. Bölüm 10'daki kontrol listesinde dört maddenin hepsi `True` olmalıdır.

Not defteri kaldığı yerden devam eder: Drive'daki ara dosyalar mevcutsa uzun adımlar (başlık okuma, pencere arşivi) atlanır. Sıfırdan çalıştırmada ~85–90 GB ham veri indirilir ve işlem birkaç saat sürer.

**Önemli:** Bölüm 8'i (pencere arşivi) aynı anda yalnızca bir kişi çalıştırmalıdır. Paylaşılan Drive klasörüne yazılan dosyalar, yazan kişinin Drive kotasından düşer.

## İP-1 sonuçları

Sonuç tabloları: `results/ip1/`.

- **Veri erişimi:** `subj0`'ın 162 kaydının tamamına erişildi (156 eğitim, 3 doğrulama, 3 test); eğitimde 50 kelimelik sözlüğe ait 307.329 pencere var. Hedef katılımcıların verisi kademeli yayımlandığı için öneride tanımlanan B planı (R2) uygulandı.
- **Katılımcı rolleri (tohum 2209):**
  - **Değerlendirme:** `subj1–12` (hipotez testleri)
  - **Geliştirme:** `subj13, 14, 15, 16, 17, 19, 20, 22` (uyarlama ayarlarının seçimi)
  - **Betimsel:** `subj18, 21` (A1–A2) ve `subj23–28, 30–32` (A1)
  - **Dışlanan:** `subj29` (kelime zamanları sistematik olarak tutarsız)
- **Uyarlama verisi:** 11. oturumdan, iç içe üç düzeyde: `A1 = 5 dk`, `A2 = 10 dk`, `A3 = oturumun tamamı`.
- **Sızıntı denetimi:** 8 otomatik testin hepsi geçti.
- **Veri kalitesi:** NaN, Inf veya düz kanal yok. `subj0`'ın 7 kaydında tek noktalı zaman hataları temizlendi; işaretlenen 60 aykırı kanal incelendi, hiçbiri çıkarılmadı.
- **Ön ölçüm:** Kaynak eğitimde darboğaz veri okuma (15–20 dk/epoch; hesaplama 0,2–0,3 dk/epoch). İP-2'nin ilk işi hızlı bir veri yükleyicidir.

Öneriden sapmalar ve gerekçeleri `results/ip1/deviations.csv` dosyasındadır.

### `results/ip1/` içeriği

| Dosya | İçerik |
| :--- | :--- |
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
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
3. Bölüm 1 ve Bölüm 2 hücrelerini çalıştırarak İP-1 doğrulamasını yapın ve pencere arşivini yerel SSD'ye (`/content/windows_500ms_local`) önbellekleyin.
4. M0 ve M1 modelleri önceden eğitilip ağırlıkları Drive'a (`MEG_2209A/ip2/m1_best.pt`) kaydedildiği için yeniden eğitim gerekmez; değerlendirme ve denetim bölümleri (Bölüm 6–10) doğrudan bu kontrol noktasını yükler.

## İP-2 sonuçları

Özet sonuç tabloları: `results/ip2/` (ayrıntılı JSON çıktıları ve model ağırlıkları ortak Drive klasöründeki `MEG_2209A/ip2/` dizinindedir).

- **Hızlı veri yükleyici (`ChunkedMEGDataset`):** Yerel SSD önbellekleme, bellek eşlemeli (`mmap`) blok okuma (`chunk_size=2048`) ve sınırlı karıştırma tamponu (`buffer_size=4096`) ile `src_train` kümesindeki 307.329 pencerenin tek epoch okuma süresi 220,22 sn (3,67 dk) ve okuma hızı 1.396 pencere/sn olarak ölçüldü (İP-1'deki 260 pencere/sn hıza göre 5,4x hızlanma).
- **Sınıf dengesizliği ve kayıp fonksiyonu:** `src_train` kümesinde en sık ve en nadir sınıflar arasında 121,24x dengesizlik tespit edildi; ters karekök frekans ağırlıklı `CrossEntropyLoss` seçildi ve temel değerlendirme ölçütü olarak `BAcc@10` kullanıldı.
- **Referans modeller (`src_test`):**
  - **M0 (`M0_LinearMean`):** `BAcc@10 = 0,2000`, `Top-1 Accuracy = 0,1503`, `Macro-F1 = 0,0052`
  - **M1 (`M1_TemporalCNN`):** 27 epoch sonunda (erken durdurma, en iyi doğrulama 22. epoch) `BAcc@10 = 0,2649`, `Top-1 Accuracy = 0,1380`, `Macro-F1 = 0,0162` elde edilerek M0 tabanının belirgin biçimde üzerine çıkıldı.
- **Gürültü girdisi kontrolü:** M1 modeline gerçek MEG pencereleri yerine standart Gauss gürültüsü (`torch.randn_like`) verildiğinde `BAcc@10` değeri `0,2649`'dan `0,2025`'e, `Top-1 Accuracy` ise `0,1380`'den `0,0269`'a (%80,5 bağıl düşüş) geriledi.
- **Zamanlama kontrolleri:** Orijinal pencerelere (`0,2649` `BAcc@10`) kıyasla `time_reverse` (`0,2394`), `time_permute` (`0,2365`) ve `circular_shift_half` (`0,2434`) bozulmalarında `0,0215–0,0284` `BAcc@10` düşüş gözlendi.
- **Etiket karıştırma birim testleri:** Orijinal etiket hizalaması (`0,2649` `BAcc@10`), karıştırılmış etiket ortalaması (`0,2030`) ve uniform rastgele etiketlerden (`0,2011` `BAcc@10`, `0,0231` `Top-1`) yüksek sonuç vererek birim testleri geçti.
- **Süre gruplu analiz (`N=2681`):** `kisa_sure` grubunda (`N=1004`, ort. `0,0837 sn`) `0,3698` `BAcc@10` ve `0,2062` `Top-1` elde edilirken; `orta_sure` (`0,2964` `BAcc@10`) ve `uzun_sure` (`0,2428` `BAcc@10`, `0,0696` `Top-1`) gruplarına doğru başarım geriledi.

### `results/ip2/` içeriği

| Dosya | İçerik |
| :--- | :--- |
| `ip2_bolum1_run_info.csv` | Çalışma ortamı, tohum ve sınıf dengesizliği özeti |
| `ip2_bolum2_dataloader_benchmark.csv` | Hızlı veri yükleyici epoch okuma süresi ve hızlanma ölçümü |
| `ip2_bolum3_loss_selection.csv` | Kayıp fonksiyonu seçenekleri ve sınıf dengesizliği bilgileri |
| `ip2_bolum4_5_models_summary.csv` | M0 ve M1 modellerinin `src_test` başarı karşılaştırması |
| `ip2_bolum6_noise_control.csv` | Gerçek MEG ve Gauss gürültüsü girdisi karşılaştırma sonuçları |
| `ip2_bolum7_timing_control.csv` | Zaman ekseni ters çevirme, karıştırma ve kaydırma kontrol sonuçları |
| `ip2_bolum8_shuffle_tests.csv` | Orijinal, karıştırılmış ve uniform rastgele etiket birim testleri |
| `ip2_bolum9_duration_grouped.csv` | Kelime/olay süresi gruplarına (`kisa_sure`, `orta_sure`, `uzun_sure`) göre doğruluk analizi |

## İP-3'ü çalıştırma

İP-3 iki not defterinden oluşur. Model ağırlıkları ve koşu kayıtları Drive'daki `MEG_2209A/ip3/` klasöründedir (bkz. `DATA.md`); tamamlanmış koşular yeniden eğitilmez, kayıttan okunur.

1. `notebooks/ip3_uzun_pencere_veri.ipynb` (CPU yeterli): `subj0`'ın kayıtlarını bir kez indirip kesilmemiş sürekli sinyal olarak `ip3/continuous_pT/` klasörüne yazar (162 kayıt, 86,6 saat, ~48 GB). Bu arşivden kesilen 500 ms pencerelerin İP-1 arşiviyle bit düzeyinde aynı olduğu doğrulanır. Arşiv Drive'da hazır olduğu için yeniden çalıştırmak gerekmez.
2. `notebooks/ip3_hibrit_model.ipynb` (L4 veya T4 GPU): **Çalışma zamanı → Tümünü çalıştır**. Bölüm 1 arşivi Colab'ın yerel diskine kopyalar (20–25 dk). Yalnız analiz için (eğitim yok) Bölüm 1'in başındaki `ONLY_EVAL_DATA` değerini `True` yapın; yalnız doğrulama ve test kayıtları kopyalanır (~2 dk).

Oturum koparsa **Tümünü çalıştır** yeterlidir: her koşu her epoch sonunda kayıt alır, tamamlanmış koşular atlanır, yarım kalan koşu son epoch'tan devam eder.

## İP-3 sonuçları

Sonuç tabloları ve seçim kayıtları: `results/ip3/`. Bütün seçimler `subj0`'ın doğrulama oturumunda yapıldı; test sonuçları başvuruya göre `subj0` için betimseldir.

- **Veri hattı:** Yeni veri yükleyiciyle İP-2'nin M1 sonucu birebir yeniden üretildi (`BAcc@10 = 0,2649`).
- **Modeller:** M1 `110.258`, E5 `449.794`, M2 `450.098` parametre. E5–M2 farkı `%0,068` (başvuru sınırı `%5`). M2'de konum bilgisi parametresiz sinüzoidal kodlamayla verildi; böylece eşleştirme her pencere uzunluğunda geçerli kaldı.
- **İP-4 için adaptör yuvaları:** M2'nin her Transformer kodlayıcı katmanında iki boş adaptör yuvası var (dikkat ve ileri besleme alt katmanı çıktısından sonra; Houlsby ve ark., 2019 düzeni). Yuvalar `nn.Identity` olduğu için parametre sayısı (`450.098`), ağırlık dosyaları ve çıktılar değişmedi. `attach_adapters(make_adapter)` yuvalara adaptör takar, `freeze_backbone()` omurgayı dondurup yalnızca adaptörleri eğitime açar. İP-3'te hiçbir eğitimde adaptör kullanılmadı; yuvalar sonradan eklendi ve eski ağırlıklarla birebir uyumlu: `seed2209` ağırlığı yeni sınıfla test `BAcc@10 = 0,3078` verdi (kayıtlı sonuçla aynı; 2.681 pencerenin tamamında ilk-10 tahmin kümesi aynı; defterde Bölüm 10).
- **Yalnız zamanlama referansı:** MEG kullanmadan, yalnız kelime süresi ve komşu kelimelere uzaklıkla doğrulamada `BAcc@10 = 0,54`.
- **Pencere seçimi (3 tohum, doğrulama):** M2 `500 ms` `0,297` · `1000 ms` `0,323` · `1500 ms` `0,334`. Önceden yazılan kurala göre `1500 ms` seçildi; karar süre grubu içi karıştırma kontrolüyle doğrulandı (net kazanç `+0,042` ve `+0,0016`). M1 ve E5 `1500 ms`'de şans düzeyine indi.
- **Hiperparametre araması (1500 ms, eşit bütçe):** 7 ayar (A0–A6); üç model için de `A5` seçildi (`lr 1e-4`, 2 epoch ısınma + kosinüs azaltma, erken durdurma en az 20 epoch'tan sonra).
- **Kaynak eğitimler (1500 ms, A5, 5 tohum, `src_test`):**
  - M2 `BAcc@10 = 0,316` (%95 GA `0,300–0,338`) · E5 `0,210` · M1 `0,207` · `M2_shuf` `0,199`
  - Eşleştirilmiş farklar: `M2−E5 +0,107` (`0,089–0,126`) · `M2−M1 +0,109` · `M2−M2_shuf +0,117`
  - Tek pencere gecikmesi: M2 `1,98 ms` · M1/E5 `0,75 ms`
- **Gürültü girdisi kontrolü:** M1 `0,201` · E5 `0,200` · M2 `0,200`; üç güven aralığı da şans düzeyini (`0,20`) içeriyor.
- **Süre grupları (beş grup):** M2 her grupta grubun temel düzeyinin (`M2_shuf`) `0,05–0,15` üzerinde; M1 ve E5 temel düzeye yakın.
- **Ek karşılaştırma, 500 ms (A0, 3 tohum, betimsel):** M2 `0,327` · M1 `0,268` · E5 `0,263`; `M2−E5 +0,064` (`0,041–0,082`). `1500 ms`'nin `500 ms`'ye üstünlüğü testte görülmedi; pencere kararı doğrulama verisiyle verildiği için değiştirilmedi.

Öneriden sapmalar ve gerekçeleri `results/ip3/deviations.csv` dosyasındadır (6 kayıt: `min_epochs`, `window_rule_condition3`, `window_confirm_shuffle`, `hparam_extension`, `r3_five_seeds`, `supplementary_500ms`).

### `results/ip3/` içeriği

| Dosya | İçerik |
| :--- | :--- |
| `run_info.json` | Çalıştırma ortamı, kütüphane sürümleri, veri sürümü, tohum |
| `m1_reproduction.json` | İP-2 M1 sonucunun yeni veri hattıyla yeniden üretimi |
| `model_configs.json`, `model_benchmark.csv` | Mimari yapılandırmalar, parametre sayıları; süre, bellek ve gecikme ön ölçümü |
| `deviations.csv` | Öneriden sapmalar ve gerekçeleri |
| `window_selection/` | Yalnız zamanlama referansı, pencere koşuları, pencere kararı (`window_decision.json`) ve karıştırma doğrulaması (`window_confirm.json`) |
| `hparam_search/` | Denenen ayarlar ve her modelin seçilen ayarı (`selected_configs.json`) |
| `final/ip3_summary.csv` | Kaynak eğitim sonuçları: model başına test/doğrulama `BAcc@10`, güven aralığı, `Top-1`, `Macro-F1`, gecikme |
| `final/ip3_paired_differences.csv` | Eşleştirilmiş farklar ve bootstrap güven aralıkları |
| `final/ip3_duration_groups.csv` | Beş süre grubunda test `BAcc@10` |
| `final/ip3_noise_control.csv` | Gürültü girdisi kontrolü |
| `final/ip3_supplementary_500ms*.csv` | 500 ms ek karşılaştırma |
| `final/final_config.json`, `final/final_summary.json` | Son eğitim yapılandırması ve özet |
| `runs/<aşama>/w<pencere>/seed<tohum>/` | Her koşunun `results.json` ve `history.csv` dosyaları (model ağırlıkları ve test logitleri Drive'dadır) |

## İP-4'ü çalıştırma

1. `notebooks/ip4_uyarlama_ayar.ipynb` dosyasını Colab'da açın ve **T4 GPU** seçin.
2. Adım 1–3, İP-3'teki `M2` ağırlıklarını doğrular, Houlsby adaptör yuvalarını test eder ve 20 hedef katılımcının (8 `dev` + 12 `eval`, 40 kayıt, `12,95` saat) 1500 ms sürekli sinyal arşivini `MEG_2209A/ip4/continuous_pT/` altına yazar. Arşiv Drive'da hazır olduğu için bu adımlar tekrar çalışmaz.
3. Adım 4–6 yalnızca 8 geliştirme (`dev`) katılımcısı üzerinde 86 ayarlık aramayı (5A + 5B) ve 5 tohumlu (`seed2209–2213`) doğrulamayı çalıştırır; tamamlanan koşular Drive'dan okunup atlanır, 12 `eval` katılımcısına hiç dokunulmaz.

## İP-4 sonuçları

Özet sonuç tabloları, kilitli ayarlar ve geliştirme grafiği: `results/ip4/` (1500 ms sürekli sinyal arşivi `continuous_pT/` ve pencere dizini `long_windows/window_index.parquet` ortak Drive klasöründeki `MEG_2209A/ip4/` altındadır). Tüm ayar seçimi ve mimari ablasyonlar yalnızca 8 geliştirme (`dev`) katılımcısında (`[13, 14, 15, 16, 17, 19, 20, 22]`) yapıldı.

- **M3 mimarisi ve sıfır-başlatma:** M2'nin 4 adaptör yuvasına (`encoder.layers.{0,1}.{adapter_attn, adapter_ff}`) darboğaz tabanlı Houlsby adaptörleri (`128 → 16 → 128`, GELU, `dropout=0,1`, `up_proj` sıfır-başlatmalı) eklendi. `seed2209` kontrol noktası `subj0 src_test` üzerinde `BAcc@10 = 0,3078` ile birebir doğrulandı; adaptörler takıldığında maksimum logit farkı `0,00e+00` kaldı. Omurga ve başlık dondurulduğunda eğitilebilir parametre sayısı `16.960 / 467.058` (**%3,63**, başvuru sınırı `%10`).
- **1500 ms hedef veri arşivi:** 20 hedef katılımcı için üretilen sürekli dosyalar İP-1'in 500 ms pencereleriyle bit düzeyinde doğrulandı (`dev_adapt: 5.394`, `dev_select: 5.545`, `eval_adapt: 15.696`, `eval_test: 16.368` pencere; `eval` kaybı `0`).
- **Sızıntısız ayar araması (86 yapılandırma, `seed2209`, sabit son epoch):**
  - Sınıflandırıcı başlığının donuk kalması (`M3_adapt_only`, `%3,63`) başlığın açılmasından (`M3_adapt_head`) hem `A1_5dk` (`0,3182` vs `0,3102`) hem `A2_tam` (`0,3395` vs `0,3311`) bütçelerinde üstün çıktı.
  - 306 kanallı giriş mekânsal adaptörü (`A1: 0,2792`, `A2: 0,3182`) az veride aşırı öğrenme nedeniyle, norm uyarlaması (`%3,99`) ise ek fayda sağlamadığı için (`A1: 0,3149`, `A2: 0,3397`) ablasyonla elendi.
- **5 kaynak tohumu geliştirme doğrulaması (`seed2209–2213`, 8 `dev` katılımcısı, ort. `BAcc@10` ± SS):**
  - `A1_5dk` (~309 pencere): `S0 = 0,2893 ± 0,0021` · `S1 = 0,2955 ± 0,0093` (`lr=3e-3, ep=10`) · `M3 = 0,3010 ± 0,0152` (`b=16, lr=3e-3, ep=15`) · `S3 = 0,3160 ± 0,0135` (`lr=3e-4, ep=10`)
  - `A2_tam` (~12 dk, ~675 pencere): `S0 = 0,2893 ± 0,0021` · `S1 = 0,3325 ± 0,0066` (`lr=1e-3, ep=20`) · `M3 = 0,3303 ± 0,0062` (`b=16, lr=1e-3, ep=25`) · `S3 = 0,3414 ± 0,0049` (`lr=3e-4, ep=10`)

Kilitli ayarlar `results/ip4/selected_adaptation_configs.json`, sapma kayıtları `results/ip4/deviations.csv` dosyasındadır.

### `results/ip4/` içeriği

| Dosya / Klasör | İçerik |
| :--- | :--- |
| `selected_adaptation_configs.json` | İP-5'e devredilen kilitli hiperparametreler (`A1_5dk`, `A2_tam`) |
| `hparam_search/step5a_summary.csv`, `step5b_summary.csv` | 86 ayarlık geliştirme araması ve mekânsal adaptör ablasyonu |
| `final_dev_5seed/dev_5seed_summary.csv`, `dev_5seed_per_subject.csv` | 5 tohumlu geliştirme doğrulama özet ve katılımcı bazlı tabloları |
| `final_dev_5seed/dev_5seed_comparison.png` | 5 tohumlu geliştirme karşılaştırma grafiği |
| `deviations.csv`, `run_info.json` | İP-4 sapma kayıtları ve çalıştırma ortamı bilgileri |

*(Not: Büyük 1500 ms sürekli sinyaller `MEG_2209A/ip4/continuous_pT/` ve pencere dizini `MEG_2209A/ip4/long_windows/window_index.parquet` ortak Drive'dadır.)*

## İP-5'i çalıştırma

1. `notebooks/ip5_uyarlama_ve_mimari_deneyler.ipynb` dosyasını Colab'da açın ve **T4 GPU** seçin.
2. **Adım 1:** İP-1 sızıntı testlerini, 12 `eval` katılımcısının `A1/A2/A3` alt kümelerini ve İP-3'teki `M1/E5/M2/M2_shuf` ağırlık eşleşmesini doğrular.
3. **Adım 2–4:** Kilitli ayarlarla 12 `eval` katılımcısı × 5 kaynak tohumu (`2209–2213`) üzerinde sırasıyla `A0` + uyarlama eğrisi (`A1–A3 × S1/M3/S3`), `M1/E5` mimari karşılaştırması (`A3–S3`) ve `H5` kontrollerini (yalnız zamanlama, gürültü, süre grubu içi karıştırma) koşar. Her `(katılımcı, tohum)` bloğu sonunda sonuç CSV'si ve tahmin logitleri (`.npz`) Drive'a kaydedilir; tamamlanan bloklar atlanır.
4. **Adım 5:** `H1–H5` istatistiksel hipotez testlerini (Wilcoxon, Friedman, Holm, 10.000 bootstrap %95 GA, sıra-iki serili korelasyon `r_rb`), 300 DPI rapor grafiklerini ve İP-6 devir dosyalarını üretir.

## İP-5 sonuçları

Özet sonuç tabloları, istatistiksel hipotez testleri ve rapor grafikleri: `results/ip5/` (İP-6 hata analizi için üretilen `180/180` sıkıştırılmış `.npz` tahmin dosyası ortak Drive klasöründeki `MEG_2209A/ip5/predictions/` altındadır).

Tüm deneyler daha önce hiç ayar aramasında kullanılmamış 12 değerlendirme katılımcısı (`subj1–12`, R2 B planı) ve 5 kaynak tohumu (`seed2209–2213`, R3 B planı) üzerinde tek seferde koşuldu (`1.260` deney kaydı). Tüm `eval_test` oturumlarında (`1.364` pencere/kişi) 50 kelimenin 45'i mevcut olduğundan 45-sınıf ampirik tabanı `10/45 = 0,2222`'dir (`M2_shuf = 0,2223` ve `M3_A3_dur_shuffle = 0,2222` bu değerle dört basamağa kadar örtüşmektedir).

- **Sıfır-atış (`A0`, 0 dk):** `M2 = 0,2656 ± 0,0213` (%95 GA `0,2541–0,2770`) · `E5 = 0,2330 ± 0,0101` · `M1 = 0,2278 ± 0,0050` · `M2_shuf = 0,2223 ± 0,0004`.
- **Uyarlama verisi–doğruluk eğrisi (`A0: 0 dk` → `A1: 4,96 dk` → `A2: 9,98 dk` → `A3: 21,57 dk`, ort. `BAcc@10`):**
  - **S1 (Yalnız Başlık, `%1,43`):** `0,2656 → 0,2597 → 0,2662 → 0,2784` (`A3` kazanç `+0,0128`, 9/12 kişi; Friedman `p = 0,0177`)
  - **M3 (Houlsby Adaptör, `%3,63`):** `0,2656 → 0,2660 → 0,2651 → 0,2761` (`A3` kazanç `+0,0105`, 9/12 kişi; Friedman `p = 0,1386`)
  - **S3 (Tam İnce Ayar, `%100`):** `0,2656 → 0,2783 → 0,2827 → 0,2926` (`A3` kazanç `+0,0270`, 10/12 kişi; Friedman `p = 0,0044`)

### Ana özet tablosu (`n = 12 eval`, 5 tohum ortalaması, `1500 ms`)

| Deney / Koşul | Eğitilen Param. | Ort. `BAcc@10` (± SS) | `%95` Bootstrap GA | `BAcc@1` | `Macro-F1` | Süre (sn/kişi) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1:** `M1` Temporal CNN (`A3–S3`) | 110.258 (%100) | 0,2246 ± 0,0023 | [0,2233 – 0,2258] | 0,0222 | 0,0060 | 2,86 |
| **E5:** Parametre-Eşit CNN (`A3–S3`) | 449.794 (%100) | 0,2246 ± 0,0023 | [0,2235 – 0,2259] | 0,0222 | 0,0061 | 4,20 |
| **E2:** `M2` CNN–Transformer (`A3–S3`) | 450.098 (%100) | **0,2926 ± 0,0260** | [0,2785 – 0,3065] | 0,0374 | 0,0245 | 8,59 |
| **E3:** `M3` Houlsby Adaptör (`A3–S2`) | **16.960 (%3,63)** | **0,2761 ± 0,0209** | [0,2646 – 0,2870] | 0,0335 | 0,0202 | 17,17 |
| **E4:** `M2` Yalnız Başlık (`A3–S1`) | 6.450 (%1,43) | 0,2784 ± 0,0222 | [0,2660 – 0,2901] | 0,0330 | 0,0231 | 9,37 |
| **A0:** `M2` Sıfır-Atış (`0 dk`) | 0 (%0,00) | 0,2656 ± 0,0213 | [0,2541 – 0,2770] | 0,0279 | 0,0202 | 0,00 |
| **H5:** `M3` Gürültü Kontrolü (`A3`) | 16.960 (%3,63) | 0,2225 ± 0,0018 | [0,2214 – 0,2234] | 0,0222 | 0,0064 | 15,25 |
| **H5:** `M3` Süre-İçi Karıştırma (`A3`) | 16.960 (%3,63) | 0,2222 ± 0,0000 | [0,2222 – 0,2222] | 0,0222 | 0,0060 | 15,28 |
| **H5:** Yalnız Zamanlama (`A3 LogReg`) | — | 0,4331 ± 0,0024 | [0,4317 – 0,4343] | 0,0657 | 0,0402 | — |
| **H5:** Yalnız Zamanlama (`src HGB`) | — | 0,6551 ± 0,0002 | [0,6549 – 0,6552] | 0,1803 | 0,1211 | — |

- **Hipotez testleri (`n = 12`, eşleştirilmiş Wilcoxon + Holm düzeltmesi):**
  - **H1 ve H4 (Desteklendi):** `M2 (A3–S3)`, `M1` ve `E5`'i 12/12 katılımcıda `+0,0680` puan geçti (`p_Holm = 0,0029`, `r_rb = 1,000`).
  - **H2 (Sınırda):** `M3 (A3–S2)`, 9/12 katılımcıda `A0`'ın üzerine çıktı (`+0,0105`, `r_rb = 0,590`, `p_Holm = 0,0771`); kişi başına depolama maliyeti `S3`'e göre 26,5 kat daha düşük (`~68 KB` vs `~1,8 MB`).
  - **H3 (Kısmen desteklendi):** `S3` için veri arttıkça anlamlı yükselme gözlendi (`A2` ve `A3` vs `A0`: `p_Holm ≤ 0,0098`); en düşük `A1` (~5 dk) düzeyinde hiçbir strateji Holm sonrası anlamlı kazanca ulaşmadı.
  - **H5 (Kısmen desteklendi):** `M3` gerçek MEG, gürültü (`+0,0536`) ve süre-içi karıştırma (`+0,0539`) kontrollerini 12/12 katılımcıda geçti (`p_Holm = 0,0029`, `r_rb = 1,000`), ancak yalnız zamanlama üst referansını aşmadı.

### `results/ip5/` içeriği

| Dosya / Klasör | İçerik |
| :--- | :--- |
| `step2_a0_zero_shot.csv`, `step2_adaptation_curve.csv`, `step2_summary_12eval.csv` | `A0` ve `A1–A3 × S1/M3/S3` ham ve özet sonuçları |
| `step3_arch_a3_s3.csv`, `step3_arch_summary_12eval.csv` | `M1` ve `E5` mimari karşılaştırma (`A3–S3`) sonuçları |
| `step4_h5_controls.csv`, `step4_timing_only.csv`, `step4_h5_summary_12eval.csv` | Gürültü, süre-içi karıştırma ve yalnız zamanlama kontrol sonuçları |
| `eval_12subj_per_subject_bacc10.csv` | 12 katılımcı bazlı 5-tohum ortalama `BAcc@10` tablosu |
| `ip5_hypothesis_tests.csv`, `ip5_friedman_h3.csv`, `ip5_master_summary_table.csv` | Wilcoxon, Friedman, Holm, bootstrap GA ve ana özet tabloları |
| `figures/fig1_adaptation_curve.png`, `fig2_arch_and_controls.png`, `fig3_per_subject_distribution.png` | 300 DPI rapor grafikleri |
| `deviations.csv`, `run_info.json` | İP-4 + İP-5 kümülatif sapma kayıtları ve çalıştırma ortamı bilgileri |

*(Not: İP-6 sınıf, kelime ve sözcük türü bazlı derin hata analizi için üretilen 180 adet sıkıştırılmış `y_true` + `float16` logit dosyası ortak Drive'da `MEG_2209A/ip5/predictions/*.npz` altındadır.)*


## İP-6'yı çalıştırma
1. `notebooks/ip6_ablasyon_hata_maliyet.ipynb` dosyasını Colab'da açın ve **T4 GPU** seçin.
2. Tüm hücreleri sırayla çalıştırın: İP-1 sızıntı doğrulaması, İP-5 istatistiklerinin bağımsız yeniden üretimi, E1–E5 / M0–M3 tablo birleştirme, Drive'daki 180 `.npz` tahmin dosyasından derin hata analizi ve T4 GPU/CPU çıkarım gecikmesi ölçümü yeniden model eğitimi gerektirmeden (~2–3 dk) tamamlanır.

## İP-6 sonuçları
Özet tablolar, bağımsız doğrulama kaydı, konsolide sapma listesi ve 300 DPI grafikler: `results/ip6/` (yedek: `MEG_2209A/ip6/`).
- **Bağımsız yeniden çalıştırma doğrulaması:** İP-1'in 8/8 sızıntı testi `PASS` olarak doğrulandı. İP-5'teki 12 eval katılımcısının 5-tohum ortalamalarından Wilcoxon, Friedman (`S1: p=0,0177`, `M3: p=0,1386`, `S3: p=0,0044`), Holm düzeltmesi ve 10.000 bootstrap %95 GA değerleri sıfırdan yeniden üretildi (maks. ortalama fark `5e-5`). İP-1–İP-5 arası 26 sapma kaydı `all_deviations_consolidated.csv` dosyasında birleştirildi.
- **Derin hata analizi (12 eval × 5 tohum, 45/50 mevcut sınıf):**
  - `eval_test`'te 0 örnekli 5 sınıf doğrulandı; 45-sınıf ampirik şans tabanı (`10/45 = 0,2222`) tüm analizlerde referans alındı.
  - Kaynak eğitim kelime sıklığı ile Top-10 doğruluğu arasında güçlü pozitif Spearman korelasyonu bulundu (**M3:** `r = 0,651, p < 0,0001`; **S3:** `r = 0,626, p < 0,0001`).
  - **Sözcük türü analizi:** İşlev kelimelerinde (`n = 39`, örn. *the, and, of, he, to*) ortalama Top-10 doğruluk A0'da `0,2977`, M3'te `0,3123`, S3'te `0,3258` iken; içerik kelimelerinde (`n = 6`) sırasıyla `0,0579`, `0,0407` ve `0,0768` düzeyinde kaldı.
- **Çıkarım gecikmesi ve maliyet (Tesla T4 GPU & CPU, 1500 ms pencere):**
  - Tek örnek GPU gecikmesi (`batch=1`): M1 `0,858 ms` · E5 `0,619 ms` · M2 (S3) `1,270 ms` · M2 (S1) `1,414 ms` · M3 (Houlsby) `2,545 ms` (CPU: `1,53–6,26 ms`; tepe VRAM `50–122 MB`).
  - M3, kişi başına yalnızca **67,8 KB** (%3,63 = 16.960 parametre) depolama maliyetiyle tam ince ayara (S3: **1.800 KB**) göre **26,5 kat** depolama avantajı sunmaktadır.

### `results/ip6/` içeriği
| Dosya | İçerik |
| :--- | :--- |
| `run_info.json`, `reproducibility_audit.json` | Çalışma ortamı ve bağımsız istatistiksel doğrulama raporu |
| `ip6_verified_hypothesis_tests.csv`, `ip6_verified_friedman_h3.csv` | Bağımsız olarak yeniden üretilmiş Wilcoxon, Holm, bootstrap ve Friedman tabloları |
| `all_deviations_consolidated.csv` | İP-1–İP-5 kümülatif sapma kayıtları (26 kayıt) |
| `final_e1_e5_matrix.csv`, `final_m0_m3_comparison.csv` | Proje önerisi Bölüm 5 E1–E5 deney matrisi ve M0–M3 nihai karşılaştırma tablosu |
| `class_error_analysis.csv`, `word_type_analysis.csv`, `subject_error_variance.csv` | Sınıf/kelime, içerik–işlev kelimesi ve katılımcı bazlı hata/varyans tabloları |
| `latency_and_cost_benchmark.csv` | T4 GPU/CPU çıkarım gecikmesi, VRAM ve depolama maliyeti ölçümleri |
| `figures/fig4_class_error_and_frequency.png`, `fig5_word_type_and_subject_variance.png`, `fig6_accuracy_cost_pareto.png` | 300 DPI hata analizi ve doğruluk–maliyet Pareto grafikleri |

## Çalışma kuralları

Bu kurallar sonuçların geçerliliği için zorunludur:

1. İP-1'in çıktıları salt okunurdur. Sonraki iş paketleri İP-1'i yeniden çalıştırmaz, çıktılarını okur. İP-1'de bir değişiklik gerekirse mevcut dosyaların üzerine yazılmaz; yeni bir sürüm klasörü (`ip1_v2`) üretilir.
2. Değerlendirme katılımcılarının 12. oturumu (`eval_test`) yalnızca nihai test için kullanılır. Hiçbir ayar, erken durdurma veya model seçimi bu veriyle yapılmaz.
3. Normalizasyon ve süre grupları yalnızca kaynak eğitim verisinden (`src_train`) hesaplanır.
4. PNPL'nin otomatik standardizasyonu (`standardize=True`) ve `WordClassification` etiketleri kullanılmaz. Standardizasyon verilen tüm kayıtlar üzerinden hesaplandığı için sızıntıya yol açar; etiketler 50 kelimelik sözlüğe göre değil, tüm kelimelere göre atanır.
5. **Her deneyin yapılandırması, tohumu, veri sürümü ve sonucu repoda kayıt altına alınır.**

## Atıf

Veri seti:

Mantegna, F., Jayalath, D., Elvers, G., Kim, T., Ballyk, B., Fung, A., Cho, S., Kwon, T., Kurth, L., Özdogan, M., Landau, G., Somaiya, P., Voets, N., Woolrich, M., & Parker Jones, O. (2026). *LibriBrain100: One hundred hours of broad and deep MEG data for neural speech decoding at scale.* arXiv preprint.

## Ekip

## Lisans
