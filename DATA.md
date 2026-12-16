# Veri açıklaması

Bu belge, ekibin ortak Google Drive klasöründe (`MyDrive/MEG_2209A`) tutulan büyük veri dosyalarını ve iş paketlerinin çıktılarını açıklar. Bu dosyalar boyutları ve veri setinin lisans koşulları nedeniyle repoda bulunmaz. İş paketlerinin küçük sonuç tabloları ve grafikleri ayrıca repodaki `results/ip1/`–`results/ip6/` klasörlerindedir.

İP-1'in çıktıları salt okunurdur. Sonraki iş paketleri bu dosyaları okur, üzerine yazmaz. İP-1'de değişiklik gerekirse yeni bir sürüm klasörü (`ip1_v2`) üretilir.

## Klasör yapısı

```text
MEG_2209A/
├── windows_500ms_pT/               # pencere arşivi (226 dosya, ~28 GB)
├── ip1/                            # İP-1 çıktıları ve ara dosyaları
├── ip2/                            # İP-2 çıktıları ve M1 ağırlıkları
├── ip3/                            # İP-3 subj0 sürekli sinyal arşivi, koşu kayıtları ve kaynak ağırlıklar
├── ip4/                            # İP-4 hedef katılımcı 1500 ms arşivi, dev ayar araması ve kilitli ayarlar
├── ip5/                            # İP-5 12 eval deney sonuçları, istatistikler ve tahmin logitleri (.npz)
└── ip6/                            # İP-6 bağımsız doğrulama, ablasyon, derin hata ve maliyet analizi çıktıları
```

## İP-2'nin kullanacağı dosyalar

Bir modeli eğitmek için gereken her şey şu dört dosyadadır:

| Dosya | Ne işe yarar |
| :--- | :--- |
| `ip1/window_manifest.parquet` | Kullanılacak her pencerenin listesi: hangi kayıttan geldiği, etiketi, rolü ve arşivdeki yeri |
| `windows_500ms_pT/*.npy` | Pencerelerin kendisi (MEG sinyali) |
| `ip1/normalization_subj0_train.npz` | Sinyali ölçeklemek için kanal ortalaması ve standart sapması |
| `ip1/participant_roles.json` | Katılımcı grupları ve dışlama gerekçeleri |

### Bir pencereyi yükleme örneği

```python
import json
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/content/drive/MyDrive/MEG_2209A")
manifest = pd.read_parquet(BASE / "ip1" / "window_manifest.parquet")
norm = np.load(BASE / "ip1" / "normalization_subj0_train.npz")

row = manifest.iloc[0]
x = np.load(BASE / "windows_500ms_pT" / row.archive_file, mmap_mode="r")[row.archive_row]   # (306, 125), float16
x = (x.astype(np.float32) - norm["mean"][:, None]) / norm["std"][:, None]               # ölçeklenmiş sinyal
y = int(row.label)                                                                       # 0–49
```

Eğitimde dosyaları Drive'dan doğrudan okumak yavaştır. Arşivi önce Colab diskine kopyalayın; İP-1'in ön ölçümüne göre rastgele sırayla okuma hesaplamadan 50–80 kat yavaş. Hızlı veri yükleyici İP-2'nin ilk işidir.

## Dikkat: iki ayrı kelime/pencere listesi

| Dosya | İçerik | Ne zaman kullanılır |
| :--- | :--- | :--- |
| `ip1/word_events.parquet` | Olay dosyalarındaki tüm kelimeler: sözlük dışındakiler, kayda sığmayanlar ve zamanı güvenilmez olanlar dahil | Neredeyse hiç. İP-1'in ara dosyası. |
| `ip1/window_manifest.parquet` | Yalnızca arşive yazılan pencereler: 50 kelimelik sözlükten, kayda sığan ve zamanı güvenilir olanlar | Model eğitimi ve değerlendirmesi için her zaman bu. |

## `window_manifest.parquet` sütunları

| Sütun | Açıklama |
| :--- | :--- |
| `record` | Kayıt kimliği, ör. `sub-1_ses-11_task-Sherlock1_run-1` |
| `subject`, `session`, `task` | Kaydın katılımcısı, oturumu ve görevi (kitap veya korpus) |
| `corpus` | Korpus: `sherlock`, `timit`, `mocha`, `podcasts` |
| `partition` | Veri setinin standart bölümü: `train`, `validation`, `test` |
| `release` | Dosya sürümü: standart (tam), `firsthalf` (ilk yarı), `firstquarter` (ilk çeyrek) |
| `participant_role` | Katılımcının projedeki rolü (aşağıdaki tablo) |
| `split_role` | Kaydın projedeki rolü (aşağıdaki tablo) |
| `word` | Kelime (küçük harf; kıvrık kesme işareti düz kesmeye çevrilmiş, ör. `it's`) |
| `label` | 0–49 arası sınıf etiketi; sıra, PNPL'nin resmî sözlüğündeki (`load_vocabulary("primary")`) sıradır |
| `onset` | Kelimenin başlangıç zamanı, saniye (olay dosyasındaki `timemeg` sütunu) |
| `duration` | Kelimenin süresi, saniye |
| `gap_prev`, `gap_next` | Önceki ve sonraki kelimenin başlangıcına uzaklık, saniye |
| `start`, `stop` | Pencerenin kayıttaki başlangıç ve bitiş örneği (250 Hz; `stop − start = 125`) |
| `event_row` | Kelimenin olay dosyasındaki satır numarası (uyaran kimliği) |
| `in_A1`, `in_A2`, `in_A3` | Pencere ilgili uyarlama alt kümesinde mi (yalnız hedef katılımcıların 11. oturumunda) |
| `in_A_all` | Pencere, katılımcının 11. oturumunda erişilebilen uyarlama verisinin tamamında mı. A1'e ulaşamayan `subj24`'ün betimsel koşulu bu sütunla seçilir; gerçek süresi `adaptation_subsets.csv` dosyasındaki `all_min` sütunundadır. |
| `archive_file`, `archive_row` | Pencerenin arşivdeki dosyası ve satırı |

`duration`, `gap_prev` ve `gap_next`, İP-2, İP-3 ve İP-5'teki zamanlama kontrolleri (yalnız zamanlama referansı, süre grupları, süre grubu içi etiket karıştırma) için hazırlanmıştır.

## Roller

`participant_role` (katılımcı düzeyi):

| Değer | Katılımcılar | Anlamı |
| :--- | :--- | :--- |
| `source` | `subj0` | Kaynak eğitim katılımcısı |
| `evaluation` | `subj1–12` | Hipotez testleri yalnızca bu kişilerde yapılır |
| `development` | `subj13, 14, 15, 16, 17, 19, 20, 22` | Uyarlama ayarları yalnızca bu kişilerde seçilir |
| `descriptive_a2` | `subj18, 21` | Betimsel; A1–A2 düzeyinde raporlanır |
| `descriptive_a1` | `subj23–28, 30–32` | Betimsel; yalnız A1 düzeyinde raporlanır |
| `excluded` | `subj29` | Hiçbir analizde kullanılmaz; manifestte yer almaz |

`split_role` (kayıt düzeyi):

| Değer | Kayıtlar | Kullanımı |
| :--- | :--- | :--- |
| `src_train` | `subj0`'ın 156 eğitim kaydı | Kaynak model eğitimi, normalizasyon, süre grupları |
| `src_validation` | `subj0`: Sherlock1 ses-11, MOCHA-TIMIT ses-2, TheMoth ses-29 | Kaynak modelde ayar seçimi ve erken durdurma |
| `src_test` | `subj0`: Sherlock1 ses-12, MOCHA-TIMIT ses-3, TheMoth ses-30 | Kaynak modelin betimsel testi |
| `eval_adapt` | Değerlendirme katılımcılarının 11. oturumu | Uyarlama (`A1 ⊂ A2 ⊂ A3`) |
| `eval_test` | Değerlendirme katılımcılarının 12. oturumu | Yalnızca nihai test. Hiçbir seçimde kullanılmaz. |
| `dev_adapt` | Geliştirme katılımcılarının 11. oturumu | Ayar seçimi için uyarlama (`A1 ⊂ A2`) |
| `dev_select` | Geliştirme katılımcılarının 12. oturumu | Uyarlama ayarlarının seçimi |
| `desc_adapt` | Betimsel katılımcıların 11. oturumu | Betimsel uyarlama |
| `desc_test` | Betimsel katılımcıların 12. oturumu | Betimsel test; hipotez testine girmez |

## Pencere arşivi (`windows_500ms_pT/`)

- Kayıt başına bir dosya (`<record>.npy`), toplam 226 dosya.
- Her dosyanın boyutu `(pencere sayısı, 306, 125)`: 306 kanal × 125 örnek (0,5 saniye, 250 Hz). Pencere, kelimenin başlangıcından itibaren 0,5 saniyedir.
- Veri tipi `float16`. Birimler: manyetometrelerde `pT`, gradiyometrelerde `pT/cm`. SI biriminden dönüşüm sabit katsayılarla (`1e12` ve `1e10`) yapılmıştır; veriden hesaplanmadığı için sızıntı yaratmaz.
- Kanal sırası tüm kayıtlarda aynıdır ve HDF5 kayıtlarındaki sıradır (102 manyetometre, 204 gradiyometre; ör. `MEG0111 mag`, `MEG0112 grad`, `MEG0113 grad`, …).
- `subj29`'un kayıtları boş dizidir (`(0, 306, 125)`).
- Veri ekibinin uyguladığı ön işleme (bozuk kanal işleme, kafa konumu düzeltmesi, SSS, çentik ve bant geçiren filtre, 250 Hz'e alt örnekleme) yeniden uygulanmamıştır.

## Normalizasyon parametreleri

`ip1/normalization_subj0_train.npz`:

| Alan | Açıklama |
| :--- | :--- |
| `mean`, `std` | 306 kanalın ortalaması ve standart sapması (`pT`, `pT/cm`) |
| `fitted_on` | Hesaplamada kullanılan kayıtlar: `subj0`'ın 156 eğitim kaydı |
| `unit` | `pT` |

Bu değerler yalnızca kaynak eğitim kayıtlarından hesaplanmıştır.

- **Uygulanan karar (İP-2–İP-5):** Aynı değerler, hedef katılımcılar dahil bütün katılımcılara ve bütün koşullara (`A0–A3` dahil) sabit olarak uygulanmıştır; kişiye özgü yeniden normalizasyona geçilmemiştir.

## `ip1/` klasöründeki diğer dosyalar

| Dosya | İçerik |
| :--- | :--- |
| `run_info.json` | İP-1'in çalıştırma bilgileri: tarih, kütüphane sürümleri, veri sürümü (Hugging Face commit), tohum |
| `data_access.csv` | Her kayıt için süre, kelime sayısı, pencere sayısı, görülen sınıf sayısı |
| `class_frequencies.csv` | 50 kelimenin bölümlere göre sayısı |
| `adaptation_subsets.csv` | Hedef katılımcılarda A1–A3 düzeylerinin gerçek süre, pencere ve sınıf sayıları |
| `event_integrity.csv` | Her kayıtta kelime zamanlarının denetimi (geriye giden zaman sayısı vb.) |
| `timing_conflicts.csv` | Zamanın geriye gittiği aralıklar; bu aralıklardaki kelimeler kullanılmamıştır |
| `quality_report.csv` | Kayıt düzeyinde sinyal kalitesi (NaN, Inf, düz ve aykırı kanallar, en büyük genlik) |
| `outlier_channels.csv` | Aykırı işaretlenen kanalların gürültü oranları |
| `leakage_tests.csv` | Sekiz sızıntı testinin sonuçları |
| `deviations.csv` | Öneriden sapmalar ve gerekçeleri |
| `benchmark.json` | Koşu süresi ve bellek ön ölçümü |
| `role_map.png`, `event_timing_drift.png` | Şekiller |
| `record_headers.csv`, `word_events.parquet`, `word_sequences.json`, `normalization_sums_subj0_train.npz` | İP-1'in kaldığı yerden devam etmek için tuttuğu ara dosyalar; sonraki iş paketlerinde kullanılmaz |

## İP-3 dosyaları (`ip3/`)

İP-3, 1000 ve 1500 ms pencereler için ayrı arşiv üretmek yerine `subj0`'ın kayıtlarını kesilmemiş sürekli sinyal olarak saklar; pencereler eğitim sırasında istenen uzunlukta kesilir. Dosya adları İP-1 arşiviyle aynıdır (`archive_file`), pencere başlangıcı manifestteki `start` sütunudur. Normalizasyon İP-1'in `normalization_subj0_train.npz` dosyasıyla yapılır.

| Yol | İçerik |
| :--- | :--- |
| `ip3/continuous_pT/<archive_file>` | `subj0`'ın 162 kaydının sürekli sinyali: `(örnek sayısı, 306)`, `float16`, `pT` / `pT/cm`, 250 Hz; toplam 86,6 saat, ~48 GB. Kanal sırası İP-1 arşiviyle aynı. |
| `ip3/continuous_pT/_progress.csv` | Arşiv üretiminin ilerleme kaydı ve kayıt uzunlukları |
| `ip3/long_windows/window_index.parquet` | Her pencerenin 500 / 1000 / 1500 ms'de kayda sığıp sığmadığı (hepsi sığıyor) |
| `ip3/runs/<aşama>/w<pencere>/seed<tohum>/` | Her koşunun kaydı: `checkpoint.pt` (kaldığı yerden devam), `<model>_best.pt` (en iyi doğrulama ağırlıkları), `history.csv`, `results.json`, `test_logits.npz` (yalnız test yapılan aşamalar) |
| `ip3/runs/final/A5/w1500/seed2209 … seed2213` | Kaynak modeller: M1, E5, M2 ve `M2_shuf`'ın en iyi doğrulama ağırlıkları (1500 ms, A5) |
| `ip3/runs/noise_control/A5/w1500/` | Gürültü girdisi kontrol koşuları |
| `ip3/window_selection/`, `ip3/hparam_search/`, `ip3/final/` | Seçim kayıtları ve sonuç tabloları (repodaki `results/ip3/` ile aynı) |
| `ip3/deviations.csv` | Öneriden sapmalar |

### Bir pencereyi sürekli arşivden kesme örneği

```python
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/content/drive/MyDrive/MEG_2209A")
manifest = pd.read_parquet(BASE / "ip1" / "window_manifest.parquet")
norm = np.load(BASE / "ip1" / "normalization_subj0_train.npz")

row = manifest[manifest.participant_role == "source"].iloc[0]
n_points = 375                                                                   # 1500 ms (500 ms: 125, 1000 ms: 250)
sig = np.load(BASE / "ip3" / "continuous_pT" / row.archive_file, mmap_mode="r")  # (örnek sayısı, 306)
x = sig[row.start:row.start + n_points].T.astype(np.float32)                     # (306, 375)
x = (x - norm["mean"][:, None]) / norm["std"][:, None]
```

Eğitimde arşiv önce Colab'ın yerel diskine kopyalanır (`ip3_hibrit_model.ipynb`, Bölüm 1). İP-3 sürekli arşivi yalnız `subj0`'ı kapsar; hedef katılımcıların (8 `dev` + 12 `eval`) sürekli arşivi aşağıda açıklanan `ip4/continuous_pT/` klasöründedir.

## İP-4 dosyaları (`ip4/`)

İP-3'te 1500 ms pencere uzunluğu sabitlendiği için, 20 hedef katılımcının (8 geliştirme `dev`: `[13, 14, 15, 16, 17, 19, 20, 22]`; 12 değerlendirme `eval`: `[1..12]`) 11. ve 12. oturum kayıtları İP-3 ile aynı biçimde sürekli sinyal olarak arşivlenmiştir. Üretilen dosyalar İP-1'in 500 ms pencere arşiviyle bit düzeyinde doğrulanmıştır.

| Yol | İçerik |
| :--- | :--- |
| `ip4/continuous_pT/<record>.npy` | 20 hedef katılımcının 40 kaydına ait sürekli MEG sinyali: `(örnek sayısı, 306)`, `float16`, `pT` / `pT/cm`, 250 Hz; toplam 12,95 saat. Yalnız Drive'da. |
| `ip4/long_windows/window_index.parquet` | `window_manifest.parquet` sütunlarına ek olarak `subj_id`, `n_samples`, `fits_500`, `fits_1000`, `fits_1500`, `common` sütunlarını içerir (`dev_adapt: 5.394`, `dev_select: 5.545`, `eval_adapt: 15.696`, `eval_test: 16.368` pencere; `eval` kaybı `0`). Yalnız Drive'da. |
| `ip4/selected_adaptation_configs.json` | 8 geliştirme (`dev`) katılımcısında kilitlenen S0, S1, M3, S3 hiperparametreleri (`A1_5dk` ve `A2_tam`; repodaki `results/ip4/` ile aynı). |
| `ip4/hparam_search/` | 86 yapılandırmalık arama (`step5a_summary.csv`, `step5b_summary.csv`) ve mekânsal adaptör ablasyonu (repodaki `results/ip4/hparam_search/` ile aynı). |
| `ip4/final_dev_5seed/` | 5 kaynak tohumlu (`seed2209–2213`) geliştirme doğrulama tabloları ve grafiği (`dev_5seed_summary.csv`, `dev_5seed_per_subject.csv`, `dev_5seed_comparison.png`; repodaki `results/ip4/final_dev_5seed/` ile aynı). |
| `ip4/deviations.csv`, `ip4/run_info.json` | İP-4 sapma kayıtları ve çalıştırma ortamı bilgileri (repodaki `results/ip4/` ile aynı). |

### Hedef katılımcıdan 1500 ms pencere kesme örneği

```python
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/content/drive/MyDrive/MEG_2209A")
w4 = pd.read_parquet(BASE / "ip4" / "long_windows" / "window_index.parquet")
norm = np.load(BASE / "ip1" / "normalization_subj0_train.npz")

row = w4[(w4.subj_id == 1) & (w4.split_role == "eval_test") & (w4.fits_1500)].sort_values("start").iloc[0]
sig = np.load(BASE / "ip4" / "continuous_pT" / f"{row.record}.npy", mmap_mode="r")  # (örnek sayısı, 306)
x = sig[row.start:row.start + 375].T.astype(np.float32)                             # (306, 375)
x = (x - norm["mean"][:, None]) / norm["std"][:, None]
```

## İP-5 dosyaları (`ip5/`)

İP-5 kapsamında 12 değerlendirme katılımcısında (`subj1–12`) 5 kaynak tohumuyla (`seed2209–2213`) yürütülen A0–A3 uyarlama eğrisi, M1/E5/M2 mimari karşılaştırmaları ve H5 zamanlama/gürültü kontrollerinin tüm özet tabloları hem `MEG_2209A/ip5/` hem de repodaki `results/ip5/` klasöründedir. İP-6 hata analizi için saklanan 180 adet sıkıştırılmış logit dosyası (`.npz`) ise boyut nedeniyle yalnız Drive'dadır.

| Yol | İçerik |
| :--- | :--- |
| `ip5/predictions/step2_sub<id>_seed<tohum>.npz` | 60 dosya (`sub01–sub12 × 2209–2213`): `y_true` (`int16`) ile `A0_{M2,M1,E5,M2_shuf}` ve `{A1,A2,A3}_{S1_head,M3_houlsby,S3_full_ft}` koşullarının `(1364, 50)` `float16` test logitleri. Yalnız Drive'da. |
| `ip5/predictions/step3_arch_sub<id>_seed<tohum>.npz` | 60 dosya: `y_true` ile `A3_S3_M1` ve `A3_S3_E5` koşullarının `(1364, 50)` `float16` test logitleri. Yalnız Drive'da. |
| `ip5/predictions/step4_ctrl_sub<id>_seed<tohum>.npz` | 60 dosya: `y_true` ile `M3_A3_noise` ve `M3_A3_dur_shuffle` kontrol koşullarının `(1364, 50)` `float16` test logitleri. Yalnız Drive'da. |
| `ip5/step2_a0_zero_shot.csv`, `step2_adaptation_curve.csv`, `step2_summary_12eval.csv` | `A0` ve `A1–A3 × S1/M3/S3` ham ve özet sonuçları (repodaki `results/ip5/` ile aynı). |
| `ip5/step3_arch_a3_s3.csv`, `step3_arch_summary_12eval.csv` | `M1` ve `E5` mimari karşılaştırma (`A3–S3`) sonuçları (repodaki `results/ip5/` ile aynı). |
| `ip5/step4_h5_controls.csv`, `step4_timing_only.csv`, `step4_h5_summary_12eval.csv` | Gürültü, süre grubu içi karıştırma ve yalnız zamanlama kontrol sonuçları (repodaki `results/ip5/` ile aynı). |
| `ip5/eval_12subj_per_subject_bacc10.csv` | 12 katılımcı bazında tüm koşulların 5-tohum ortalama `BAcc@10` tablosu (repodaki `results/ip5/` ile aynı). |
| `ip5/ip5_hypothesis_tests.csv`, `ip5_friedman_h3.csv`, `ip5_master_summary_table.csv` | Wilcoxon, Friedman, Holm, 10.000 bootstrap %95 GA, `r_rb` ve ana özet tablosu (repodaki `results/ip5/` ile aynı). |
| `ip5/figures/fig1_adaptation_curve.png`, `fig2_arch_and_controls.png`, `fig3_per_subject_distribution.png` | 300 DPI rapor grafikleri (repodaki `results/ip5/figures/` ile aynı). |
| `ip5/deviations.csv`, `ip5/run_info.json` | İP-4 + İP-5 kümülatif sapma kayıtları ve çalıştırma ortamı bilgileri (repodaki `results/ip5/` ile aynı). |

### İP-6 hata analizi için tahmin logitlerini yükleme ve kelime bilgisiyle eşleştirme örneği

Tüm `.npz` dosyalarındaki satır sırası, ilgili katılımcının `eval_test` pencerelerinin `start` sütununa göre artan sırasıyla birebir aynıdır (1.364 pencere/kişi, 45/50 mevcut sınıf):

```python
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/content/drive/MyDrive/MEG_2209A")
w4 = pd.read_parquet(BASE / "ip4" / "long_windows" / "window_index.parquet")

sid, seed = 1, 2209
te_meta = (w4[(w4.subj_id == sid) & (w4.split_role == "eval_test") & (w4.fits_1500)]
           .sort_values(["record", "start"]).reset_index(drop=True))
pred = np.load(BASE / "ip5" / "predictions" / f"step2_sub{sid:02d}_seed{seed}.npz")
assert (te_meta["label"].to_numpy() == pred["y_true"]).all(), "Etiket sırası uyuşmadı!"
logits_m3_a3 = pred["A3_M3_houlsby"].astype(np.float32)  # (1364, 50)
top1_pred = logits_m3_a3.argmax(axis=1)
```

## İP-6 dosyaları (`ip6/`)

İP-6 kapsamında yeni büyük ham veri veya pencere arşivi üretilmemiştir; tüm analizler Drive'daki mevcut `ip1/`, `ip4/` ve `ip5/predictions/*.npz` (180 tahmin dosyası) çıktıları üzerinden yeniden model eğitimi yapılmaksızın gerçekleştirilmiştir. Üretilen 11 tablo/JSON dosyası ve 3 adet 300 DPI grafik hem `MEG_2209A/ip6/` hem de repodaki `results/ip6/` klasöründedir.

| Yol | İçerik |
| :--- | :--- |
| `ip6/reproducibility_audit.json`, `ip6/run_info.json` | İP-1 (8/8 PASS) ve İP-5 istatistiksel bulgularının bağımsız yeniden çalıştırma doğrulama fark raporu (`maks. fark 5e-5`) ve ortam bilgileri (repodaki `results/ip6/` ile aynı). |
| `ip6/ip6_verified_hypothesis_tests.csv`, `ip6/ip6_verified_friedman_h3.csv` | 12 eval katılımcısı × 5 tohum üzerinden sıfırdan yeniden üretilen Wilcoxon, Holm, `r_rb`, 10.000 bootstrap %95 GA ve Friedman (`A0–A3`) test tabloları (repodaki `results/ip6/` ile aynı). |
| `ip6/all_deviations_consolidated.csv` | İP-1'den İP-5'e kadarki toplam 26 yöntemsel sapma kaydının tek tabloda birleştirilmiş nihai hali (repodaki `results/ip6/` ile aynı). |
| `ip6/final_e1_e5_matrix.csv`, `ip6/final_m0_m3_comparison.csv` | Proje önerisi Bölüm 5 `E1–E5` ablasyon matrisi ve `M0–M3` mimari/parametre verimliliği karşılaştırma tabloları (repodaki `results/ip6/` ile aynı). |
| `ip6/class_error_analysis.csv`, `ip6/word_type_analysis.csv` | 45 mevcut sınıf için kelime frekansı–doğruluk analizi ile işlev (`n=39`) ve içerik (`n=6`) kelimesi karşılaştırma tabloları (repodaki `results/ip6/` ile aynı). |
| `ip6/subject_error_variance.csv` | 12 değerlendirme katılımcısının bireysel uyarlama kazancı ve 5 tohum arası varyans tablosu (repodaki `results/ip6/` ile aynı). |
| `ip6/latency_and_cost_benchmark.csv` | Tesla T4 GPU ve CPU üzerinde 1500 ms tek pencere (`batch=1`) çıkarım gecikmesi, tepe VRAM ve kişi başı depolama maliyeti ölçümleri (repodaki `results/ip6/` ile aynı). |
| `ip6/figures/fig4_class_error_and_frequency.png`, `fig5_word_type_and_subject_variance.png`, `fig6_accuracy_cost_pareto.png` | 300 DPI rapor grafikleri: kelime sıklığı korelasyonu, sözcük türü/katılımcı varyansı ve doğruluk–gecikme–depolama Pareto analizi (repodaki `results/ip6/figures/` ile aynı). |

## Veri sürümü

| Hugging Face deposu | Commit |
| :--- | :--- |
| `pnpl/LibriBrain` | `5a7c332b34fc7be329c4df3e527a41f67bfd878f` |
| `pnpl/LibriBrain2` | `78443d024480c66bf340073c69bef50af8d1d335` |

Kütüphane: `pnpl==0.2.0`.
