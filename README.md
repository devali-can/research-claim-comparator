# Research Claim Comparator

Araştırma projesinin hipotez ve katkı iddialarını, bir makaleden çıkarılmış ve
kaynak alıntıları doğrulanmış claim'lerle karşılaştırır. Sonuçları JSON ve
Markdown raporları olarak üretir.

## Mimari

Proje Markdown/PDF → doğrulanmış claim korpusu → dense aday getirme → isteğe bağlı
yerel cross-encoder reranking → comparator → kanıt bağlantılı rapor.
Yerel E5, attention-mask ile mean pooling ve L2 normalizasyonu kullanır.
Pipeline, rerank@25 için 25 aday getirebilir; comparator'a en fazla 5 aday verir.
Bu ablation ayrıca BM25 ve RRF seçeneklerini üretim davranışını değiştirmeden ölçer.

## Hızlı Çevrimdışı MVP Demosu

Yerel `.venv` etkin olduğunda, önbellekteki E5-small + mMiniLM modelleriyle
varsayılan D05 vakasını tek komutla çalıştır:

```powershell
python scripts/demo_mvp.py
```

Özel sorguyu aynı yerel modellerle canlı çalıştır:

```powershell
python scripts/demo_mvp.py --query "GPT-4'ün doğru kanıt ve getirilen parçalar koşullarındaki doğruluğu nasıldır?"
```

Varsayılan olarak ağ erişimi kapalıdır; model indirilmez ve EVREN kullanılmaz.
Demo, rerank@25 öncesi/sonrası ilk 5 kanıtı, sıra değişimini ve kaynak alıntılarını
gösterir. Referans vakalarında R@3/R@5 hesaplanır; özel sorguda gold metriği yoktur.
Rapor: `artifacts/demo_mvp_report.md`. `--output` ile yol değiştirilebilir.

## Kurulum ve kullanım

Python 3.11+ ve model/bağımlılıkların önceden kurulmuş olması gerekir.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e . pytest
```

### Çevrimdışı yerel ablation

E5-small ve mMiniLM cross-encoder önbellekte bulunmalıdır. Koşucu model yüklerken
local_files_only=True kullanır ve ağ bağlantılarını engeller. EVREN ile E5-base
yalnızca mevcut JSON sıralamalarından okunur; yeni EVREN isteği veya model indirmesi yoktur.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\.venv\Scripts\python.exe scripts/run_ablation.py --overwrite --update-readme
```

### Ana karşılaştırma CLI'sı

Bayraklar mevcut scripts/run_rcc.py arayüzüne aittir. Yardım çevrimdışı açılabilir:

```powershell
.\.venv\Scripts\python.exe scripts/run_rcc.py --help
```

Aşağıdaki ayrı iş akışı EVREN kimlik bilgisi ve API erişimi gerektirir; tam
çevrimdışı değildir. HF_HUB_OFFLINE yalnızca Hugging Face model erişimini sınırlar.
Ablation bu komutu çalıştırmaz.

```powershell
.\.venv\Scripts\python.exe scripts/run_rcc.py `
  --project examples/multihop-rerank-project.md `
  --paper sample_paper.pdf `
  --config examples/demo-config.json `
  --output-dir reports/rcc-demo `
  --rerank-top-k 25
```

## Ablation sonuçları

<!-- ABLATION_TABLE_START -->

Veri seti SHA-256: `196b840834a91f50f4dd19ad7386d319f097f41b16ed8eeb94f18073813c6d91`

Korpus SHA-256: `ed31e1a2d545ec36ced17b42cfba69d4c0ea28d9e2b4b77398350477959847f7`


| Yöntem | 1. Aşama | Rerank | R@3 | R@5 | R@10 | R@25 | R@50 | Medyan Süre (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| bm25 | live_cpu | kapalı | 0.5729 | 0.6667 | 0.6979 | 0.8438 | 0.8438 | 0.392 |
| dense_e5_small | live_cpu | kapalı | 0.6042 | 0.6979 | 0.7396 | 0.9375 | 0.9375 | 28.785 |
| dense_e5_base | saved_replay | kapalı | 0.5208 | 0.5208 | 0.7708 | 0.9062 | 1.0000 | 0.002 (replay) |
| dense_evren | saved_replay | kapalı | 0.6042 | 0.7396 | 0.9375 | 1.0000 | 1.0000 | 0.002 (replay) |
| hybrid_rrf_e5_small | live_cpu | kapalı | 0.5729 | 0.6042 | 0.8021 | 0.8438 | 0.8750 | 23.114 |
| hybrid_rrf_evren | saved_replay | kapalı | 0.5417 | 0.6979 | 0.8438 | 0.8438 | 0.8750 | 0.691 (replay) |
| dense_e5_small_rerank25 | live_cpu | @25 | 0.7188 | 0.7812 | 0.8125 | 0.9375 | 0.9375 | 707.616 |
| dense_evren_rerank25 | saved_replay | @25 | 0.7812 | 0.8750 | 0.9062 | 1.0000 | 1.0000 | 487.145 (replay + rerank) |
| hybrid_rrf_e5_small_rerank25 | live_cpu | @25 | 0.6562 | 0.6875 | 0.7812 | 0.8438 | 0.8750 | 542.100 |
| hybrid_rrf_evren_rerank25 | saved_replay | @25 | 0.6562 | 0.6875 | 0.7812 | 0.8438 | 0.8750 | 499.421 (replay + rerank) |

### Bulgular ve ölçüm sınırları

- Ana ölçüt R@5'e göre en yüksek sonuç: `dense_evren_rerank25`; R@5 = **0.8750**.
- EVREN + rerank@25: R@3/5/10 = 0.7812/0.8750/0.9062; RRF + E5-small + rerank@25: 0.6562/0.6875/0.7812.
- `dense_e5_small_rerank25` için ilk aşamanın R@25 tavanı 0.9375, R@50 değeri 0.9375. Yalnızca ilk 25'in sıralanması R@25/R@50'yi değiştirmez; ilk 25 dışında kalan gold, reranking ile ilk beşe giremez.
- `dense_evren_rerank25` için ilk aşamanın R@25 tavanı 1.0000, R@50 değeri 1.0000. Yalnızca ilk 25'in sıralanması R@25/R@50'yi değiştirmez; ilk 25 dışında kalan gold, reranking ile ilk beşe giremez.
- `hybrid_rrf_e5_small_rerank25` için ilk aşamanın R@25 tavanı 0.8438, R@50 değeri 0.8750. Yalnızca ilk 25'in sıralanması R@25/R@50'yi değiştirmez; ilk 25 dışında kalan gold, reranking ile ilk beşe giremez.
- `hybrid_rrf_evren_rerank25` için ilk aşamanın R@25 tavanı 0.8438, R@50 değeri 0.8750. Yalnızca ilk 25'in sıralanması R@25/R@50'yi değiştirmez; ilk 25 dışında kalan gold, reranking ile ilk beşe giremez.
- Referans **tek makale, 8 vaka, 123 claim** içerir. Bir vakanın Recall'u 0'dan 1'e değişirse makro skor **12.5 yüzde puan** oynar. Çoklu-gold vakalarda tek gold kazanımının katkısı daha küçüktür. Genelleme için bağımsız makaleler gerekir.
- H01/C01 önceden görülmüş geliştirme vakalarıdır; gold etiketler bütün alakalı claim'leri kapsamaz. Çıkarılmamış kaynak kanıtı Recall paydasına eklenmez.
- Süreler bir ısınma çağrısından sonra sorgu başına ölçülür; model yükleme, korpus embedding'i ve BM25 indeks hazırlığı hariçtir. Hazırlık süreleri JSONL'dedir.
- Replay süreleri önceki EVREN/API veya E5-base çıkarım maliyetini içermez; canlı CPU süreleriyle uçtan uca hız kıyası değildir. EVREN hibritlerinde BM25/RRF yerelde hesaplanır.
- BM25 yalnızca pozitif skorları döndürür; sıfır skorlu adaylarla kuyruk doldurulmaz. Listede olmayan gold sırası JSONL'de null'dır.
- RRF k0=60; aday havuzu: 123. Bu havuz, eski candidate_k=20 deneyinden farklıdır.
- Yerel E5 ve cross-encoder max_length=512 kullanır. EVREN'in kayıtlı sıralaması korunur; sunucu tarafındaki token sınırı yeniden ayarlanmaz.
- Tablo ve bu bulgular `artifacts/ablation_runs.jsonl` üzerinden otomatik üretilir. Her satır veri/korpus hash'lerine ek olarak record_sha256 içerir.

<!-- ABLATION_TABLE_END -->

## Yeniden üretme ve testler

JSONL varsayılan olarak temiz üretilir; --append eski hash'li satırları korur.
CPU thread ve yerel model batch boyutları 4'tür; süreler donanıma bağlıdır. Aynı günlükten tabloyu
yeniden üretmek model veya ağ erişimi gerektirmez:

```powershell
.\.venv\Scripts\python.exe scripts/render_ablation_table.py
.\.venv\Scripts\python.exe -m pytest tests/test_local_embeddings.py tests/test_ablation.py
.\.venv\Scripts\python.exe -m pytest
```
