# Hybrid retrieval değerlendirmesi

Tarih: 5 Aralık 2026 (Europe/Istanbul).

## API’siz duman testi

Komut (repo kökünden):

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_hybrid.py -p no:cacheprovider
```

```text
.                                                                        [100%]
1 passed in 2.58s

```

Test çıkış kodu: 0. Testte embedding/API çağrısı: 0.

Üç sentetik claim ve sabit iki boyutlu tensor kullanıldı. Dense ilk 2: PC01, PC02; BM25 ilk 2: PC02, PC03. candidate_k=2 ve top_k=1 ile ortak PC02 birinci seçilir.

Mevcut RRF enumerate ile sıfırdan sayar: PC02 katkısı 1/61 + 1/60 = 0.033060109290. Bu test mevcut davranışı doğrular; 1’den başlayan sıra tanımına geçilmedi, sıralama ve RRF kodu değiştirilmedi.

## Gerçek veri koşusu

Komut (aynı betik duman testini de çalıştırır):

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/run_hybrid_retrieval_example.py
```

Çıktı top_k=5; hybrid candidate_k=20. BM25 indeksi bir kez kurulur. Makale embedding’leri bir kez, her sorgunun embedding’i bir kez üretilir; dense ve hybrid aynı tensor nesnelerini kullanır. Otomatik retry ve comparator çağrısı yoktur.

Yöntem süreleri tek ölçümdür; embedding ve indeks hazırlama hariçtir. Tanısal tam sıralama süreleri bu ölçümlere dahil değildir. BM25 yalnızca pozitif skorlu adayları içerir. Hybrid hedef sıraları, candidate_k=20 sabit tutularak iki listenin birleşiminde hesaplanır; 123 claim’in tamamının hybrid sırası değildir.

- `artifacts/multihop-rerank-example/project.json` — SHA-256: `40cda903ba40769de479c1266b2d276feafc6d7c3d56e86888ce34c1698f50b9`
- `artifacts/full-paper-thinking-false/results.json` — SHA-256: `ed31e1a2d545ec36ced17b42cfba69d4c0ea28d9e2b4b77398350477959847f7`

Claim sayısı: 123; kayıt sırası korunmuştur.

BM25 indeks hazırlama: 0.002098 sn.

## Embedding çağrıları

embed_texts çağrı denemesi: 3; başarılı: 3. Başarısız deneme varsa başarılı API sonucu olarak sayılmadı.

| Girdi | Metin sayısı | Durum | Tensor şekli | Süre (sn) |
|---|---:|---|---|---:|
| 123 claim | 123 | başarılı | [123, 4096] | 6.296278 |
| H01 | 1 | başarılı | [1, 4096] | 0.569380 |
| C01 | 1 | başarılı | [1, 4096] | 0.725181 |

Embedding çağrı süreleri toplamı: 7.590839 sn.

## H01

Sorgu: Aynı aday havuzu ve aynı K değeri kullanıldığında, yeniden sıralama eklemek yalnızca embedding benzerliğiyle sıralamaya göre ilgili kanıtların getirilme başarısını artırır.

### Dense

Süre: 0.003894 sn. Tanısal sıralamadaki aday sayısı: 123.

| Sıra | Claim | Skor | Metin |
|---:|---|---:|---|
| 1 | PC78 | 0.692522466 | Embedding modeli kullanılarak 20 ilgili parça getirildikten sonra, Reranker kullanılarak top-K parça ek olarak seçilmektedir. |
| 2 | PC74 | 0.662406504 | Geri getirme adımında, sorgu aynı embedding modeli kullanılarak dönüştürülmüş ve sorgu embedding'i ile en yüksek kosinüs benzerliğine sahip en ilgili top-K parça getirilmiştir. |
| 3 | PC93 | 0.605549216 | jina-embeddings-v2-base-en, hem reranker kullanıldığında hem de kullanılmadığında diğer değerlendirilen embedding modellerine kıyasla (MRR@10 için 0.0621-0.1412 aralığında) en düşük retrieval performansını sergilemiştir. |
| 4 | PC92 | 0.590910316 | Table 5'e göre, bge-reranker-large ile kullanıldığında voyage-02 embedding modeli 0.7467 Hits@10 ve 0.586 MRR@10 performans göstererek tablodaki en yüksek sonuçları elde etmiştir. |
| 5 | PC05 | 0.583854198 | Birinci deneyde, çoklu hop sorguları için kanıt geri getirmede farklı gömme (embedding) modelleri karşılaştırılmaktadır. |

### BM25

Süre: 0.000400 sn. Tanısal sıralamadaki aday sayısı: 63.

| Sıra | Claim | Skor | Metin |
|---:|---|---:|---|
| 1 | PC92 | 10.303714234 | Table 5'e göre, bge-reranker-large ile kullanıldığında voyage-02 embedding modeli 0.7467 Hits@10 ve 0.586 MRR@10 performans göstererek tablodaki en yüksek sonuçları elde etmiştir. |
| 2 | PC74 | 9.841934499 | Geri getirme adımında, sorgu aynı embedding modeli kullanılarak dönüştürülmüş ve sorgu embedding'i ile en yüksek kosinüs benzerliğine sahip en ilgili top-K parça getirilmiştir. |
| 3 | PC21 | 6.984980051 | Ardından, aynı köprü-konu veya köprü-varlıkla ilgili spesifik çok adımlı sorgular ve bunlara doğru cevaplar eşliğinde GPT4 kullanılarak üretilir. |
| 4 | PC93 | 6.570378727 | jina-embeddings-v2-base-en, hem reranker kullanıldığında hem de kullanılmadığında diğer değerlendirilen embedding modellerine kıyasla (MRR@10 için 0.0621-0.1412 aralığında) en düşük retrieval performansını sergilemiştir. |
| 5 | PC78 | 5.871884269 | Embedding modeli kullanılarak 20 ilgili parça getirildikten sonra, Reranker kullanılarak top-K parça ek olarak seçilmektedir. |

### Hybrid

Süre: 0.000801 sn. Tanısal sıralamadaki aday sayısı: 30.

| Sıra | Claim | Skor | Metin |
|---:|---|---:|---|
| 1 | PC74 | 0.032786885 | Geri getirme adımında, sorgu aynı embedding modeli kullanılarak dönüştürülmüş ve sorgu embedding'i ile en yüksek kosinüs benzerliğine sahip en ilgili top-K parça getirilmiştir. |
| 2 | PC92 | 0.032539683 | Table 5'e göre, bge-reranker-large ile kullanıldığında voyage-02 embedding modeli 0.7467 Hits@10 ve 0.586 MRR@10 performans göstererek tablodaki en yüksek sonuçları elde etmiştir. |
| 3 | PC78 | 0.032291667 | Embedding modeli kullanılarak 20 ilgili parça getirildikten sonra, Reranker kullanılarak top-K parça ek olarak seçilmektedir. |
| 4 | PC93 | 0.032002048 | jina-embeddings-v2-base-en, hem reranker kullanıldığında hem de kullanılmadığında diğer değerlendirilen embedding modellerine kıyasla (MRR@10 için 0.0621-0.1412 aralığında) en düşük retrieval performansını sergilemiştir. |
| 5 | PC05 | 0.028445513 | Birinci deneyde, çoklu hop sorguları için kanıt geri getirmede farklı gömme (embedding) modelleri karşılaştırılmaktadır. |

### Hedef aday sıraları

| Hedef | Yöntem | Sıra | Top-5 durumu |
|---|---|---|---|
| PC92 | Dense | 4 | ilk 5 içinde |
| PC92 | BM25 | 1 | ilk 5 içinde |
| PC92 | Hybrid | 2 | ilk 5 içinde |
| PC93 | Dense | 3 | ilk 5 içinde |
| PC93 | BM25 | 4 | ilk 5 içinde |
| PC93 | Hybrid | 4 | ilk 5 içinde |

Hybrid / Dense top-5 farkı — kazandırdığı: yok; çıkardığı: yok.

Hybrid / BM25 top-5 farkı — kazandırdığı: PC05; çıkardığı: PC21.

## C01

Sorgu: Bu proje, çok adımlı sorularda önce embedding benzerliğiyle 20 aday getiren, ardından yeniden sıralamayla top-K kanıt seçen iki aşamalı bir retrieval yaklaşımı sunar.

### Dense

Süre: 0.001089 sn. Tanısal sıralamadaki aday sayısı: 123.

| Sıra | Claim | Skor | Metin |
|---:|---|---:|---|
| 1 | PC78 | 0.729387999 | Embedding modeli kullanılarak 20 ilgili parça getirildikten sonra, Reranker kullanılarak top-K parça ek olarak seçilmektedir. |
| 2 | PC74 | 0.718113065 | Geri getirme adımında, sorgu aynı embedding modeli kullanılarak dönüştürülmüş ve sorgu embedding'i ile en yüksek kosinüs benzerliğine sahip en ilgili top-K parça getirilmiştir. |
| 3 | PC24 | 0.682111263 | Birinci deney, çok adımlı sorgular için ilgili kanıtları almak amacıyla farklı gömme modellerinin karşılaştırılmasını içermektedir. |
| 4 | PC05 | 0.670760334 | Birinci deneyde, çoklu hop sorguları için kanıt geri getirmede farklı gömme (embedding) modelleri karşılaştırılmaktadır. |
| 5 | PC93 | 0.609675467 | jina-embeddings-v2-base-en, hem reranker kullanıldığında hem de kullanılmadığında diğer değerlendirilen embedding modellerine kıyasla (MRR@10 için 0.0621-0.1412 aralığında) en düşük retrieval performansını sergilemiştir. |

### BM25

Süre: 0.000431 sn. Tanısal sıralamadaki aday sayısı: 75.

| Sıra | Claim | Skor | Metin |
|---:|---|---:|---|
| 1 | PC78 | 12.010008473 | Embedding modeli kullanılarak 20 ilgili parça getirildikten sonra, Reranker kullanılarak top-K parça ek olarak seçilmektedir. |
| 2 | PC19 | 9.229679405 | Her bir kanıt parçası GPT-4'e girilir ve modelden kanıtı bir iddiaya yeniden ifade etmesi istenir; bu iddia, ayrıştırılmış bir konu ve varlıkla netleştirilir. |
| 3 | PC117 | 8.838477741 | Etkileşimin iki yaratıcı arasında olması, tartışmanın aciliyetini yeniden körüklemiştir. |
| 4 | PC33 | 8.648385761 | Tek adımlı (single-hop) sorgulardan farklı olarak, çok adımlı sorguların cevapları tek bir kanıt parçasından doğrudan türetilemez. |
| 5 | PC21 | 8.629453223 | Ardından, aynı köprü-konu veya köprü-varlıkla ilgili spesifik çok adımlı sorgular ve bunlara doğru cevaplar eşliğinde GPT4 kullanılarak üretilir. |

### Hybrid

Süre: 0.002058 sn. Tanısal sıralamadaki aday sayısı: 32.

| Sıra | Claim | Skor | Metin |
|---:|---|---:|---|
| 1 | PC78 | 0.033333333 | Embedding modeli kullanılarak 20 ilgili parça getirildikten sonra, Reranker kullanılarak top-K parça ek olarak seçilmektedir. |
| 2 | PC74 | 0.031318816 | Geri getirme adımında, sorgu aynı embedding modeli kullanılarak dönüştürülmüş ve sorgu embedding'i ile en yüksek kosinüs benzerliğine sahip en ilgili top-K parça getirilmiştir. |
| 3 | PC32 | 0.030536131 | Bu çalışma, çok adımlı (multi-hop) sorguları, cevap için birden fazla destekleyici kanıt parçasını getirip bunlar üzerinde akıl yürütmeyi gerektiren sorgular olarak tanımlar. |
| 4 | PC93 | 0.029709507 | jina-embeddings-v2-base-en, hem reranker kullanıldığında hem de kullanılmadığında diğer değerlendirilen embedding modellerine kıyasla (MRR@10 için 0.0621-0.1412 aralığında) en düşük retrieval performansını sergilemiştir. |
| 5 | PC69 | 0.029631255 | MultiHop-RAG veri kümesindeki çok adımlı sorguların %42,18'i (1078 adet) cevaplama için 2 kanıt gerektirmektedir. |

### Hedef aday sıraları

| Hedef | Yöntem | Sıra | Top-5 durumu |
|---|---|---|---|
| PC78 | Dense | 1 | ilk 5 içinde |
| PC78 | BM25 | 1 | ilk 5 içinde |
| PC78 | Hybrid | 1 | ilk 5 içinde |

Hybrid / Dense top-5 farkı — kazandırdığı: PC32, PC69; çıkardığı: PC24, PC05.

Hybrid / BM25 top-5 farkı — kazandırdığı: PC74, PC32, PC93, PC69; çıkardığı: PC19, PC117, PC33, PC21.

## Yorum sınırı

Bu iki örnek için aday seçimi karşılaştırmasıdır. Hedef ID’ler bütün alakalı claim’lerin etiketlenmiş kümesi değildir; Recall@5 veya genel başarı artışı iddiası çıkarılmadı. Skorlar yöntemler arasında aynı ölçek olarak yorumlanmamalıdır.

Gerçek veri koşusu durumu: tamamlandı.

## Sekiz vakalı geliştirme değerlendirmesi

Bu bölüm önceki H01/C01 koşusuna eklenmiştir. Sekiz sorgu aynı 123 claim üzerinde yeniden çalıştırıldı; önceki bölümün sayıları korunur. Tek makale ve elle seçilmiş geliştirme örnekleridir; genel başarı veya bağımsız test kümesi sonucu değildir.

### Önceden sabitlenen referans

Referans: `reports/hybrid-retrieval-reference.json`.

SHA-256: `196b840834a91f50f4dd19ad7386d319f097f41b16ed8eeb94f18073813c6d91`. Sabitleme zamanı: 2026-12-05T02:22:34.858128+03:00.

D01–D06 etiketleri yeni sıralamalar görülmeden claim ve özgün kaynak okunarak seçildi. H01/C01 önceki sonuçları bilinen iki vakadır; eski hedefleri korundu. Koşu sonunda referans özeti tekrar doğrulandı; etiketler değiştirilmedi. Recall, önceden belirlenen hedef kanıt kümesi üzerindedir; olası bütün alakalı claim’lerin eksiksiz etiketlendiği iddia edilmez.

`Recall@K = |ilk K içindeki referans claim’ler| / |referans claim’ler|`. Destek ve karşıt kanıt aynı şekilde alakalı sayılır. Sıfır skorlu BM25 adayları eklenmez; K, çıktı için üst sınırdır. Makalede olup claim metnine çıkarılmamış kanıt Recall paydasına alınmaz.

| Vaka | Tür | Önceden seçilen hedefler | Kaynak blokları |
|---|---|---|---|
| H01 | legacy_hypothesis | PC92, PC93 | p7-b1 |
| C01 | legacy_contribution | PC78 | p6-b5 |
| D01 | exact_technical_term_and_extraction_gap | PC75 | p6-b5 |
| D02 | semantic_paraphrase | PC15, PC37, PC38, PC61 | p2-b4, p3-b10, p5-b4 |
| D03 | turkish_query_english_claims | PC43, PC44 | p4-b5 |
| D04 | numeric_condition | PC83 | p6-b10 |
| D05 | counterevidence | PC89, PC91, PC94 | p6-b11, p7-b3 |
| D06 | english_query_turkish_claim_and_numeric | PC68, PC69 | p5-b11, p6-b1 |

D01 çıkarım kapsamı notu: p7-b1’de bge-large-en-v1.5 için Hits@10 0.6718 → 0.7183 vardır. Bu sayısal sonuç 123 claim’in metinlerinde temsil edilmemektedir. PC75 modelin test edildiğini söyler; sayısal yanıtı vermez. Bu nedenle D01 Recall=1 olsa bile sorgunun bütün yanıtı bulunmuş sayılmaz. Eksik sayısal claim bu deneyde retrieval kaybı olarak sayılmadı.

### Çevrimdışı testler ve mevcut hatalar

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_hybrid.py -p no:cacheprovider -rx
```

```text
...xx                                                                    [100%]
=========================== short test summary info ===========================
XFAIL tests/test_hybrid.py::test_rrf_first_rank_uses_one_based_definition - RRF uses zero-based ranks; conventional RRF starts at 1
XFAIL tests/test_hybrid.py::test_rank_hybrid_empty_corpus_returns_no_matches - rank_hybrid passes pool_k=0 to BM25 on an empty corpus
3 passed, 2 xfailed in 2.25s
```

İlk duman testi, boş BM25 listesi durumunda dense sırasının korunması ve ortak adayın iki katkıyı toplaması geçti. İki bilinen hata strict xfail ile görünür tutuldu; xfail başarılı özellik olarak sayılmadı:

- `reciprocal_rank_fusion` sıraları 0’dan başlatıyor: birinci katkı 1/60; 1’den başlayan RRF tanımında 1/61 olmalı. Sonuçlar mevcut üretim koduyla ölçüldü.
- Boş claim havuzunda `rank_hybrid`, BM25’e top_k=0 geçiriyor ve ValueError üretiyor. Bu deneyin 123 claim’lik havuzunu etkilemedi.

Üretim modüllerinin SHA-256 değerleri koşu öncesi ve sonrası referansla aynı bulundu. Comparator çağrısı ve otomatik retry yapılmadı.

### Çalıştırma ve süre kapsamı

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/run_hybrid_development_evaluation.py --reference-sha256 196b840834a91f50f4dd19ad7386d319f097f41b16ed8eeb94f18073813c6d91
```

Hybrid her K için candidate_k=20 kullanır. Dense ve hybrid aynı corpus tensor’ını ve aynı sorgu tensor dilimini kullanır. Hazırlık, embedding ve sıralama ayrı ölçülür. Sıralama süresi: bir ısınma çağrısından sonra beş yerel tekrarın medyanıdır; ek embedding çağrısı yapılmaz. Tanısal tam sıralama ayrıca çalıştırılır, medyan süreye dahil değildir. Bu küçük CPU ölçümleri genel gecikme kıyası değildir.

BM25 indeks hazırlama: 0.003890 sn.

| Embedding isteği | Metin sayısı | Tensor şekli | Süre (sn) |
|---|---:|---|---:|
| 123 claim | 123 | [123, 4096] | 4.835997 |
| 8 sorgu | 8 | [8, 4096] | 1.064175 |

Başarılı embedding çağrısı: 2; toplam 5.900172 sn. Sekiz sorgu tek batch’te embed edildi; sorgu başına embedding süresi uydurulmadı.

### Ortalama Recall@K

Aşağıdakiler sorgu başına Recall değerlerinin makro ortalamasıdır. Yeni altı vaka ayrıca gösterilir; H01/C01 ile karıştırılıp kör test sonucu sayılmaz.

| Kapsam | Yöntem | Recall@3 | Recall@5 (ana ölçüm) | Recall@10 |
|---|---|---:|---:|---:|
| 8 vaka | Dense | 0.6042 | 0.7396 | 0.9375 |
| 8 vaka | BM25 | 0.5729 | 0.6667 | 0.6979 |
| 8 vaka | Hybrid | 0.5417 | 0.6979 | 0.9062 |
| 6 yeni vaka | Dense | 0.5556 | 0.6528 | 0.9167 |
| 6 yeni vaka | BM25 | 0.5139 | 0.5556 | 0.5972 |
| 6 yeni vaka | Hybrid | 0.4722 | 0.5972 | 0.8750 |

### H01: legacy_hypothesis

Sorgu: Aynı aday havuzu ve aynı K değeri kullanıldığında, yeniden sıralama eklemek yalnızca embedding benzerliğiyle sıralamaya göre ilgili kanıtların getirilme başarısını artırır.

Referans hedefler: PC92, PC93.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Top-5 medyan (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.5000 | 1.0000 | 1.0000 | PC78, PC74, PC93, PC92, PC05 | 0.1579 |
| BM25 | 0.5000 | 1.0000 | 1.0000 | PC92, PC74, PC21, PC93, PC78 | 0.3542 |
| Hybrid | 0.5000 | 1.0000 | 1.0000 | PC74, PC92, PC78, PC93, PC05 | 0.7820 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC78, PC74, PC93 | PC78, PC74, PC93, PC92, PC05, PC10, PC77, PC79, PC81, PC24 |
| BM25 | PC92, PC74, PC21 | PC92, PC74, PC21, PC93, PC78, PC63, PC118, PC14, PC117, PC19 |
| Hybrid | PC74, PC92, PC78 | PC74, PC92, PC78, PC93, PC05, PC75, PC30, PC48, PC36, PC19 |

Hedef sıraları: dense tüm 123 claim’de; BM25 pozitif adaylarda; hybrid iki ilk-20 listesinin birleşiminde. Havuz dışı, ilk 5 dışında demektir.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC92 | 4 (ilk 5 içinde) | 1 (ilk 5 içinde) | 2 (ilk 5 içinde) |
| PC93 | 3 (ilk 5 içinde) | 4 (ilk 5 içinde) | 4 (ilk 5 içinde) |

Kazanç/kayıp yalnızca sabit referans kanıtları üzerindedir; listede görülen her yeni ID alakalı kabul edilmez.

| K | Hybrid’in kıyaslandığı yöntem | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | PC92 | PC93 |
| 3 | BM25 | yok | yok |
| 5 | Dense | yok | yok |
| 5 | BM25 | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | yok | yok |

### C01: legacy_contribution

Sorgu: Bu proje, çok adımlı sorularda önce embedding benzerliğiyle 20 aday getiren, ardından yeniden sıralamayla top-K kanıt seçen iki aşamalı bir retrieval yaklaşımı sunar.

Referans hedefler: PC78.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Top-5 medyan (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 1.0000 | 1.0000 | 1.0000 | PC78, PC74, PC24, PC05, PC93 | 0.2617 |
| BM25 | 1.0000 | 1.0000 | 1.0000 | PC78, PC19, PC117, PC33, PC21 | 0.6485 |
| Hybrid | 1.0000 | 1.0000 | 1.0000 | PC78, PC74, PC32, PC93, PC69 | 0.8622 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC78, PC74, PC24 | PC78, PC74, PC24, PC05, PC93, PC32, PC10, PC69, PC17, PC80 |
| BM25 | PC78, PC19, PC117 | PC78, PC19, PC117, PC33, PC21, PC26, PC32, PC74, PC69, PC15 |
| Hybrid | PC78, PC74, PC32 | PC78, PC74, PC32, PC93, PC69, PC05, PC17, PC101, PC19, PC24 |

Hedef sıraları: dense tüm 123 claim’de; BM25 pozitif adaylarda; hybrid iki ilk-20 listesinin birleşiminde. Havuz dışı, ilk 5 dışında demektir.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC78 | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) |

Kazanç/kayıp yalnızca sabit referans kanıtları üzerindedir; listede görülen her yeni ID alakalı kabul edilmez.

| K | Hybrid’in kıyaslandığı yöntem | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | yok |
| 3 | BM25 | yok | yok |
| 5 | Dense | yok | yok |
| 5 | BM25 | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | yok | yok |

### D01: exact_technical_term_and_extraction_gap

Sorgu: bge-large-en-v1.5 deneyde test edildi mi; Hits@10 skoru reranker öncesi ve sonrası kaçtır?

Referans hedefler: PC75.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Top-5 medyan (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.0000 | 0.0000 | 1.0000 | PC92, PC77, PC79, PC81, PC93 | 0.2136 |
| BM25 | 1.0000 | 1.0000 | 1.0000 | PC75, PC84, PC92, PC77, PC78 | 0.3519 |
| Hybrid | 1.0000 | 1.0000 | 1.0000 | PC92, PC77, PC75, PC84, PC79 | 0.7592 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC92, PC77, PC79 | PC92, PC77, PC79, PC81, PC93, PC78, PC105, PC84, PC75, PC101 |
| BM25 | PC75, PC84, PC92 | PC75, PC84, PC92, PC77, PC78, PC93, PC06, PC79, PC25, PC05 |
| Hybrid | PC92, PC77, PC75 | PC92, PC77, PC75, PC84, PC79, PC93, PC78, PC05, PC11, PC25 |

Hedef sıraları: dense tüm 123 claim’de; BM25 pozitif adaylarda; hybrid iki ilk-20 listesinin birleşiminde. Havuz dışı, ilk 5 dışında demektir.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC75 | 9 (ilk 5 dışında) | 1 (ilk 5 içinde) | 3 (ilk 5 içinde) |

Kazanç/kayıp yalnızca sabit referans kanıtları üzerindedir; listede görülen her yeni ID alakalı kabul edilmez.

| K | Hybrid’in kıyaslandığı yöntem | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | PC75 | yok |
| 3 | BM25 | yok | yok |
| 5 | Dense | PC75 | yok |
| 5 | BM25 | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | yok | yok |

### D02: semantic_paraphrase

Sorgu: Bilgi depomuz sorunun cevabını içermiyorsa, sistemin tahmin uydurmak yerine bilgi eksikliğini belirtmesi beklenir; bu sınama neyi ölçer?

Referans hedefler: PC15, PC37, PC38, PC61.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Top-5 medyan (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.5000 | 0.7500 | 1.0000 | PC15, PC97, PC38, PC61, PC76 | 0.2878 |
| BM25 | 0.2500 | 0.5000 | 0.7500 | PC38, PC107, PC53, PC105, PC61 | 0.4566 |
| Hybrid | 0.5000 | 0.7500 | 0.7500 | PC38, PC15, PC107, PC61, PC105 | 0.6434 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC15, PC97, PC38 | PC15, PC97, PC38, PC61, PC76, PC99, PC107, PC112, PC82, PC37 |
| BM25 | PC38, PC107, PC53 | PC38, PC107, PC53, PC105, PC61, PC15, PC16, PC04, PC84, PC71 |
| Hybrid | PC38, PC15, PC107 | PC38, PC15, PC107, PC61, PC105, PC85, PC101, PC97, PC53, PC76 |

Hedef sıraları: dense tüm 123 claim’de; BM25 pozitif adaylarda; hybrid iki ilk-20 listesinin birleşiminde. Havuz dışı, ilk 5 dışında demektir.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC15 | 1 (ilk 5 içinde) | 6 (ilk 5 dışında) | 2 (ilk 5 içinde) |
| PC37 | 10 (ilk 5 dışında) | pozitif eşleşme yok | 17 (ilk 5 dışında) |
| PC38 | 3 (ilk 5 içinde) | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) |
| PC61 | 4 (ilk 5 içinde) | 5 (ilk 5 içinde) | 4 (ilk 5 içinde) |

Kazanç/kayıp yalnızca sabit referans kanıtları üzerindedir; listede görülen her yeni ID alakalı kabul edilmez.

| K | Hybrid’in kıyaslandığı yöntem | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | yok |
| 3 | BM25 | PC15 | yok |
| 5 | Dense | yok | yok |
| 5 | BM25 | PC15 | yok |
| 10 | Dense | yok | PC37 |
| 10 | BM25 | yok | yok |

### D03: turkish_query_english_claims

Sorgu: Haberlerin dil modellerinin eğitiminde görülmüş olma ihtimalini azaltmak için hangi tarih aralığı seçildi ve bu seçimin gerekçesi nedir?

Referans hedefler: PC43, PC44.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Top-5 medyan (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 1.0000 | 1.0000 | 1.0000 | PC44, PC46, PC43, PC47, PC106 | 0.2198 |
| BM25 | 0.0000 | 0.0000 | 0.0000 | PC101, PC24, PC46, PC82, PC81 | 0.5288 |
| Hybrid | 0.0000 | 0.0000 | 1.0000 | PC46, PC82, PC101, PC81, PC61 | 0.7104 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC44, PC46, PC43 | PC44, PC46, PC43, PC47, PC106, PC04, PC45, PC16, PC82, PC100 |
| BM25 | PC101, PC24, PC46 | PC101, PC24, PC46, PC82, PC81, PC85, PC61, PC15, PC107, PC19 |
| Hybrid | PC46, PC82, PC101 | PC46, PC82, PC101, PC81, PC61, PC44, PC24, PC43, PC47, PC106 |

Hedef sıraları: dense tüm 123 claim’de; BM25 pozitif adaylarda; hybrid iki ilk-20 listesinin birleşiminde. Havuz dışı, ilk 5 dışında demektir.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC43 | 3 (ilk 5 içinde) | pozitif eşleşme yok | 8 (ilk 5 dışında) |
| PC44 | 1 (ilk 5 içinde) | pozitif eşleşme yok | 6 (ilk 5 dışında) |

Kazanç/kayıp yalnızca sabit referans kanıtları üzerindedir; listede görülen her yeni ID alakalı kabul edilmez.

| K | Hybrid’in kıyaslandığı yöntem | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | PC43, PC44 |
| 3 | BM25 | yok | yok |
| 5 | Dense | yok | PC43, PC44 |
| 5 | BM25 | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | PC43, PC44 | yok |

### D04: numeric_condition

Sorgu: İlk üretim deneyinde en iyi 6 parça getirilir ve getirilen metnin toplam uzunluğu 2.048 tokenı aşmaz.

Referans hedefler: PC83.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Top-5 medyan (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 1.0000 | 1.0000 | 1.0000 | PC83, PC94, PC81, PC78, PC24 | 0.2333 |
| BM25 | 1.0000 | 1.0000 | 1.0000 | PC83, PC74, PC113, PC31, PC30 | 0.3169 |
| Hybrid | 1.0000 | 1.0000 | 1.0000 | PC83, PC81, PC113, PC78, PC31 | 0.4940 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC83, PC94, PC81 | PC83, PC94, PC81, PC78, PC24, PC113, PC96, PC37, PC112, PC82 |
| BM25 | PC83, PC74, PC113 | PC83, PC74, PC113, PC31, PC30, PC81, PC14, PC78, PC96, PC39 |
| Hybrid | PC83, PC81, PC113 | PC83, PC81, PC113, PC78, PC31, PC96, PC94, PC37, PC30, PC115 |

Hedef sıraları: dense tüm 123 claim’de; BM25 pozitif adaylarda; hybrid iki ilk-20 listesinin birleşiminde. Havuz dışı, ilk 5 dışında demektir.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC83 | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) |

Kazanç/kayıp yalnızca sabit referans kanıtları üzerindedir; listede görülen her yeni ID alakalı kabul edilmez.

| K | Hybrid’in kıyaslandığı yöntem | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | yok |
| 3 | BM25 | yok | yok |
| 5 | Dense | yok | yok |
| 5 | BM25 | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | yok | yok |

### D05: counterevidence

Sorgu: Alınan metinle beslenen GPT-4'ün başarısı, doğru kanıtın verildiği koşulla aynıdır.

Referans hedefler: PC89, PC91, PC94.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Top-5 medyan (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.3333 | 0.6667 | 1.0000 | PC94, PC63, PC19, PC97, PC91 | 0.2179 |
| BM25 | 0.3333 | 0.3333 | 0.3333 | PC94, PC97, PC42, PC57, PC21 | 0.2090 |
| Hybrid | 0.3333 | 0.3333 | 1.0000 | PC94, PC97, PC21, PC82, PC54 | 0.3837 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC94, PC63, PC19 | PC94, PC63, PC19, PC97, PC91, PC17, PC89, PC54, PC21, PC06 |
| BM25 | PC94, PC97, PC42 | PC94, PC97, PC42, PC57, PC21, PC100, PC82, PC99, PC03, PC105 |
| Hybrid | PC94, PC97, PC21 | PC94, PC97, PC21, PC82, PC54, PC19, PC91, PC89, PC56, PC49 |

Hedef sıraları: dense tüm 123 claim’de; BM25 pozitif adaylarda; hybrid iki ilk-20 listesinin birleşiminde. Havuz dışı, ilk 5 dışında demektir.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC89 | 7 (ilk 5 dışında) | 18 (ilk 5 dışında) | 8 (ilk 5 dışında) |
| PC91 | 5 (ilk 5 içinde) | 17 (ilk 5 dışında) | 7 (ilk 5 dışında) |
| PC94 | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) |

Kazanç/kayıp yalnızca sabit referans kanıtları üzerindedir; listede görülen her yeni ID alakalı kabul edilmez.

| K | Hybrid’in kıyaslandığı yöntem | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | yok |
| 3 | BM25 | yok | yok |
| 5 | Dense | yok | PC91 |
| 5 | BM25 | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | PC89, PC91 | yok |

### D06: english_query_turkish_claim_and_numeric

Sorgu: What proportion of MultiHop-RAG questions require exactly two supporting pieces of evidence, and what is their count?

Referans hedefler: PC68, PC69.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Top-5 medyan (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.5000 | 0.5000 | 0.5000 | PC69, PC109, PC66, PC108, PC64 | 0.2695 |
| BM25 | 0.5000 | 0.5000 | 0.5000 | PC68, PC108, PC109, PC66, PC67 | 0.3037 |
| Hybrid | 0.0000 | 0.5000 | 0.5000 | PC109, PC108, PC66, PC111, PC68 | 0.4552 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC69, PC109, PC66 | PC69, PC109, PC66, PC108, PC64, PC111, PC70, PC65, PC03, PC01 |
| BM25 | PC68, PC108, PC109 | PC68, PC108, PC109, PC66, PC67, PC111, PC79, PC44, PC80, PC49 |
| Hybrid | PC109, PC108, PC66 | PC109, PC108, PC66, PC111, PC68, PC79, PC65, PC80, PC110, PC84 |

Hedef sıraları: dense tüm 123 claim’de; BM25 pozitif adaylarda; hybrid iki ilk-20 listesinin birleşiminde. Havuz dışı, ilk 5 dışında demektir.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC68 | 15 (ilk 5 dışında) | 1 (ilk 5 içinde) | 5 (ilk 5 içinde) |
| PC69 | 1 (ilk 5 içinde) | 25 (ilk 5 dışında) | 11 (ilk 5 dışında) |

Kazanç/kayıp yalnızca sabit referans kanıtları üzerindedir; listede görülen her yeni ID alakalı kabul edilmez.

| K | Hybrid’in kıyaslandığı yöntem | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | PC69 |
| 3 | BM25 | yok | PC68 |
| 5 | Dense | PC68 | PC69 |
| 5 | BM25 | yok | yok |
| 10 | Dense | PC68 | PC69 |
| 10 | BM25 | yok | yok |

### C01: değişen dört adayın kaynak incelemesi

Bu inceleme comparator çıktısı değildir. Önceki koşuda eklenen PC32/PC69 ve çıkan PC24/PC05 özgün alıntılarıyla karşılaştırıldı:

| Claim | Kaynak | Kaynağın söylediği | C01 kararı için ek bilgi |
|---|---|---|---|
| PC32 | p3-b5, s.3 | Multi-hop sorgu birden fazla kanıtı getirmeyi ve bunlar üzerinde akıl yürütmeyi gerektirir. | Tanımı açıklığa kavuşturur; 20 aday → reranker → top-K yöntemini göstermez. |
| PC69 | p6-b1, s.6, Table 4 | İki kanıt gerektiren 1078 sorgu, %42,18. | Veri kümesinin kanıt gereksinimini nicelleştirir. Gerekli gerçek kanıt sayısı, ilk getirilen aday sayısı veya top-K ayarı değildir. İki aşamalı yöntemin varlığına yeni kanıt sağlamaz. |
| PC24 | p2-b6, s.2 | İlk deney farklı embedding modellerini kanıt getirme için karşılaştırır. | Deney kapsamını verir; iki aşamalı yöntem tarifini içermez. |
| PC05 | p1-b6, s.1 | İlk deney farklı embedding modellerini çok adımlı sorgularda karşılaştırır. | PC24 ile büyük ölçüde yinelenen deney özeti. |

Kaynak alıntıları:

- **PC32 / p3-b5**: We define a multi-hop query as one that requires retrieving and reasoning over multiple pieces of supporting evidence to provide an answer.

- **PC69 / p6-b1**: | 2                         |    1078 | 42.18%       |

- **PC24 / p2-b6**: The first experiment involves a comparison of different embedding models for retrieving relevant evidence for multi-hop queries.

- **PC05 / p1-b6**: The first experiment compares different embedding models for retrieving evidence for multi-hop queries.

Bu yeniden koşuda dense top-5: PC78, PC74, PC24, PC05, PC93; hybrid top-5: PC78, PC74, PC32, PC93, PC69.

PC32 ve PC69 bağlam çeşitliliği getirir; C01’in tarif ettiği özgül mimarinin makalede bulunduğuna dair yeni belirleyici bilgi getirmez. PC24/PC05’in kaybı iki benzer genel deney özetini azaltır. Doğrudan dayanak PC78’in p6-b5’teki ‘20 related chunks … top-K … Reranker’ pasajıdır. Bu nedenle aday değişimini karar kalitesinde ölçülmüş iyileşme saymıyoruz; comparator çalıştırılmadı.

### Sonuçların sınırı

D05’te %56 ve %89 koşulları eşitlik iddiasına karşıt kanıttır; bunların getirilmesi retrieval başarısıdır. İki ayrı kolu anlatan PC89/PC91 birlikte okunur; PC94 iki kolu tek claim’de verir. H01’de aynı başlangıç havuzunun kontrol edildiği bu kaynaklardan otomatik çıkarılamaz.

Sekiz vaka elle seçilmiş geliştirme örnekleridir. Kaynak/claim çiftlerine göre üretilmiş sorgular ve önceki H01/C01 bilgisi seçim yanlılığı oluşturabilir. Claim düzeyindeki Recall yinelenen kanıtları ayrı hedef sayabilir; belge düzeyinde eksiksiz kanıt kapsamı veya nihai karar doğruluğu değildir. Sonuç tek makalenin 123 claim’iyle sınırlıdır.

Tam skorlar, hedef sıraları ve bütün K’ların zaman örnekleri: `reports/hybrid-retrieval-development-results.json`. Üretim mantığı ve referanslar korunmuştur.

## İki hata düzeltildikten sonraki sabit referans koşusu

Önceki hata bulguları ve sayısal sonuçlar yukarıda tarihsel kayıt olarak korunmuştur. Bu bölüm yalnızca iki düzeltmeden sonraki koşuyu anlatır.

### Düzeltmeler ve çevrimdışı test

- RRF artık `enumerate(ranking, start=1)` kullanır. rank_constant=60 için ilk katkı 1/61 = 0.016393442623; dense’de ikinci, BM25’te birinci ortak adayın toplamı 1/62 + 1/61 = 0.032522474881 olur.
- `rank_hybrid`, boş claim_ids için iki sıralayıcıya gitmeden `[]` döndürür. Testte sıralayıcılar çağrılırlarsa hata verecek şekilde değiştirilerek bu sözleşme denetlendi.
- İki eski strict xfail işareti kaldırıldı; bu kontroller artık normal testtir. Tokenizer, BM25 formülü ve referans etiketleri değiştirilmedi.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_hybrid.py -p no:cacheprovider -rx
```

```text
.....                                                                    [100%]
5 passed in 8.29s
```

Gerçek embedding isteği yalnızca bu testler geçtikten sonra başlatıldı.

### Referans ve yeniden çalıştırma koşulları

Referans SHA-256: `196b840834a91f50f4dd19ad7386d319f097f41b16ed8eeb94f18073813c6d91`. Önceki sekiz sorgu ve 123 claim aynı sırayla kullanıldı; kaynak dosyaların özetleri doğrulandı. Referans JSON’una ve önceki ham sonuç JSON’una yazılmadı.

Hybrid candidate_k=20; bütün yöntemlerde K=3,5,10 ve ana ölçüm top-5. Kayıtlı geçerli embedding tensörü bulunamadı; önceki JSON yalnızca skor ve sıraları tutuyordu. qwen3-embedding-8b ile 123 claim ve 8 sorgu iki istekte yeniden embed edildi. Bu yeni koşuda dense ve hybrid aynı corpus tensor’ını ve aynı sorgu dilimini kullandı. Önceki koşuyla embedding bitlerinin eşitliği varsayılmadı.

Koşu, geçici `rcc_hybrid_fix_eval.py` sürücüsüyle repo kökünden .venv Python’unda çalıştırıldı. Mevcut geliştirme betiğinin eski üretim kodu SHA kontrolü ve bölüm tekrarını engelleyen kontrolü nedeniyle betik değiştirilmedi; yeni koşu ayrı bölüm olarak eklendi. Sabit JSON’daki hybrid.py özeti düzeltme öncesi sürümü gösterir; bu özet tarihsel olarak korunur. bm25.py ve retrieval.py özetleri hâlâ aynıdır.

Yeni üretim kodu özetleri:

- `src\rcc\hybrid.py`: `aa5ba28116a3776897b2f12c0e7c6df4af5e23be8a982ebbb0cf6f849f0a2c08`
- `src\rcc\bm25.py`: `f96484aca6c3ac7c357abf0be3658f9b7a7823bc911f73daeb3fc66514f29099`
- `src\rcc\retrieval.py`: `7ab243433c56bae334c4cc722b40dfc60aacc8096eb74767cfbbab7275a27429`

### Hazırlık ve süreler

BM25 indeks hazırlama: 0.002573 sn.

| Embedding | Metin sayısı | Şekil | Süre (sn) |
|---|---:|---|---:|
| 123 claim | 123 | [123, 4096] | 5.203665 |
| 8 sabit sorgu | 8 | [8, 4096] | 1.100182 |

Başarılı embedding çağrısı: 2; toplam 6.303847 sn. Comparator ve otomatik retry yok. Sıralama süreleri bir ısınmadan sonra beş yerel tekrarın medyanıdır; embedding, indeks hazırlama ve tanısal tam sıralama bu sürelere dahil değildir.

### Yeni ortalama Recall@K

Sorgu başına Recall’un makro ortalaması; değişmeyen önceden seçilmiş kanıt hedefleri üzerinde. Makalede olup claim’e çıkarılmamış kanıtlar, özellikle D01’in bge modeline ait sayısal tablo sonucu, paydada yoktur.

| Kapsam | Yöntem | Recall@3 | Recall@5 | Recall@10 |
|---|---|---:|---:|---:|
| 8 vaka | Dense | 0.6042 | 0.7396 | 0.9375 |
| 8 vaka | BM25 | 0.5729 | 0.6667 | 0.6979 |
| 8 vaka | Hybrid | 0.4167 | 0.6979 | 0.9688 |
| 6 yeni geliştirme vakası | Dense | 0.5556 | 0.6528 | 0.9167 |
| 6 yeni geliştirme vakası | BM25 | 0.5139 | 0.5556 | 0.5972 |
| 6 yeni geliştirme vakası | Hybrid | 0.3056 | 0.5972 | 0.9583 |

### Yalnızca RRF sıra düzeltmesinin kontrolü

Embedding yeniden üretiminin etkisini ayırmak için önceki koşunun kaydedilmiş dense ve BM25 ilk-20 listeleri yeni RRF’ye ayrıca verildi. Bu işlem embedding kullandığı veya yeniden ürettiği iddiası taşımaz; sabit aday listelerinde yalnızca 0’dan 1’e sıra başlangıcı değişiminin etkisini ölçer.

| Vaka | Önceki hybrid Recall@3/5/10 | Aynı eski listeler + düzeltilmiş RRF | Top-5 eklenen / çıkan ID |
|---|---|---|---|
| H01 | 0.5000/1.0000/1.0000 | 0.5000/1.0000/1.0000 | yok / yok |
| C01 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | yok / yok |
| D01 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | yok / yok |
| D02 | 0.5000/0.7500/0.7500 | 0.5000/0.7500/0.7500 | yok / yok |
| D03 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000 | yok / yok |
| D04 | 1.0000/1.0000/1.0000 | 1.0000/1.0000/1.0000 | yok / yok |
| D05 | 0.3333/0.3333/1.0000 | 0.3333/0.3333/1.0000 | yok / yok |
| D06 | 0.0000/0.5000/0.5000 | 0.0000/0.5000/0.5000 | yok / yok |

### Yeni koşu: H01

Sorgu: Aynı aday havuzu ve aynı K değeri kullanıldığında, yeniden sıralama eklemek yalnızca embedding benzerliğiyle sıralamaya göre ilgili kanıtların getirilme başarısını artırır.

Referans: PC92, PC93.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Medyan top-5 (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.5000 | 1.0000 | 1.0000 | PC78, PC74, PC93, PC92, PC05 | 0.1654 |
| BM25 | 0.5000 | 1.0000 | 1.0000 | PC92, PC74, PC21, PC93, PC78 | 0.3947 |
| Hybrid | 0.5000 | 1.0000 | 1.0000 | PC74, PC92, PC78, PC93, PC05 | 0.9013 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC78, PC74, PC93 | PC78, PC74, PC93, PC92, PC05, PC10, PC77, PC79, PC81, PC24 |
| BM25 | PC92, PC74, PC21 | PC92, PC74, PC21, PC93, PC78, PC63, PC118, PC14, PC117, PC19 |
| Hybrid | PC74, PC92, PC78 | PC74, PC92, PC78, PC93, PC05, PC75, PC30, PC48, PC36, PC19 |

Hedef sıraları: dense 123 claim’in tamamında, BM25 pozitif sonuçlarda, hybrid iki ilk-20 listesinin birleşiminde.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC92 | 4 (ilk 5 içinde) | 1 (ilk 5 içinde) | 2 (ilk 5 içinde) |
| PC93 | 3 (ilk 5 içinde) | 4 (ilk 5 içinde) | 4 (ilk 5 içinde) |

Kazanç/kayıp sabit referans kanıtları üzerinde hesaplanır. Önceki hybrid satırı farklı embedding koşusuyla kıyas içerir; saf düzeltme etkisi yukarıdaki ayrı kontroldedir.

| K | Hybrid’in kıyaslandığı kol | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | PC92 | PC93 |
| 3 | BM25 | yok | yok |
| 3 | Önceki hybrid | yok | yok |
| 5 | Dense | yok | yok |
| 5 | BM25 | yok | yok |
| 5 | Önceki hybrid | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | yok | yok |
| 10 | Önceki hybrid | yok | yok |

### Yeni koşu: C01

Sorgu: Bu proje, çok adımlı sorularda önce embedding benzerliğiyle 20 aday getiren, ardından yeniden sıralamayla top-K kanıt seçen iki aşamalı bir retrieval yaklaşımı sunar.

Referans: PC78.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Medyan top-5 (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 1.0000 | 1.0000 | 1.0000 | PC78, PC74, PC24, PC05, PC93 | 0.2808 |
| BM25 | 1.0000 | 1.0000 | 1.0000 | PC78, PC19, PC117, PC33, PC21 | 0.6421 |
| Hybrid | 1.0000 | 1.0000 | 1.0000 | PC78, PC74, PC32, PC93, PC69 | 1.3456 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC78, PC74, PC24 | PC78, PC74, PC24, PC05, PC93, PC32, PC10, PC69, PC17, PC80 |
| BM25 | PC78, PC19, PC117 | PC78, PC19, PC117, PC33, PC21, PC26, PC32, PC74, PC69, PC15 |
| Hybrid | PC78, PC74, PC32 | PC78, PC74, PC32, PC93, PC69, PC05, PC17, PC101, PC19, PC24 |

Hedef sıraları: dense 123 claim’in tamamında, BM25 pozitif sonuçlarda, hybrid iki ilk-20 listesinin birleşiminde.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC78 | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) |

Kazanç/kayıp sabit referans kanıtları üzerinde hesaplanır. Önceki hybrid satırı farklı embedding koşusuyla kıyas içerir; saf düzeltme etkisi yukarıdaki ayrı kontroldedir.

| K | Hybrid’in kıyaslandığı kol | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | yok |
| 3 | BM25 | yok | yok |
| 3 | Önceki hybrid | yok | yok |
| 5 | Dense | yok | yok |
| 5 | BM25 | yok | yok |
| 5 | Önceki hybrid | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | yok | yok |
| 10 | Önceki hybrid | yok | yok |

### Yeni koşu: D01

Sorgu: bge-large-en-v1.5 deneyde test edildi mi; Hits@10 skoru reranker öncesi ve sonrası kaçtır?

Referans: PC75.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Medyan top-5 (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.0000 | 0.0000 | 1.0000 | PC92, PC77, PC79, PC81, PC93 | 0.2276 |
| BM25 | 1.0000 | 1.0000 | 1.0000 | PC75, PC84, PC92, PC77, PC78 | 0.3701 |
| Hybrid | 0.0000 | 1.0000 | 1.0000 | PC92, PC77, PC84, PC75, PC79 | 0.4528 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC92, PC77, PC79 | PC92, PC77, PC79, PC81, PC93, PC78, PC105, PC84, PC101, PC75 |
| BM25 | PC75, PC84, PC92 | PC75, PC84, PC92, PC77, PC78, PC93, PC06, PC79, PC25, PC05 |
| Hybrid | PC92, PC77, PC84 | PC92, PC77, PC84, PC75, PC79, PC93, PC78, PC05, PC11, PC25 |

Hedef sıraları: dense 123 claim’in tamamında, BM25 pozitif sonuçlarda, hybrid iki ilk-20 listesinin birleşiminde.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC75 | 10 (ilk 5 dışında) | 1 (ilk 5 içinde) | 4 (ilk 5 içinde) |

Kazanç/kayıp sabit referans kanıtları üzerinde hesaplanır. Önceki hybrid satırı farklı embedding koşusuyla kıyas içerir; saf düzeltme etkisi yukarıdaki ayrı kontroldedir.

| K | Hybrid’in kıyaslandığı kol | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | yok |
| 3 | BM25 | yok | PC75 |
| 3 | Önceki hybrid | yok | PC75 |
| 5 | Dense | PC75 | yok |
| 5 | BM25 | yok | yok |
| 5 | Önceki hybrid | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | yok | yok |
| 10 | Önceki hybrid | yok | yok |

### Yeni koşu: D02

Sorgu: Bilgi depomuz sorunun cevabını içermiyorsa, sistemin tahmin uydurmak yerine bilgi eksikliğini belirtmesi beklenir; bu sınama neyi ölçer?

Referans: PC15, PC37, PC38, PC61.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Medyan top-5 (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.5000 | 0.7500 | 1.0000 | PC15, PC38, PC97, PC61, PC76 | 0.1933 |
| BM25 | 0.2500 | 0.5000 | 0.7500 | PC38, PC107, PC53, PC105, PC61 | 0.3113 |
| Hybrid | 0.5000 | 0.7500 | 0.7500 | PC38, PC15, PC107, PC61, PC105 | 0.6933 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC15, PC38, PC97 | PC15, PC38, PC97, PC61, PC76, PC99, PC107, PC112, PC82, PC37 |
| BM25 | PC38, PC107, PC53 | PC38, PC107, PC53, PC105, PC61, PC15, PC16, PC04, PC84, PC71 |
| Hybrid | PC38, PC15, PC107 | PC38, PC15, PC107, PC61, PC105, PC85, PC101, PC97, PC53, PC76 |

Hedef sıraları: dense 123 claim’in tamamında, BM25 pozitif sonuçlarda, hybrid iki ilk-20 listesinin birleşiminde.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC15 | 1 (ilk 5 içinde) | 6 (ilk 5 dışında) | 2 (ilk 5 içinde) |
| PC37 | 10 (ilk 5 dışında) | ilk 5 dışında; pozitif eşleşme yok | 17 (ilk 5 dışında) |
| PC38 | 2 (ilk 5 içinde) | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) |
| PC61 | 4 (ilk 5 içinde) | 5 (ilk 5 içinde) | 4 (ilk 5 içinde) |

Kazanç/kayıp sabit referans kanıtları üzerinde hesaplanır. Önceki hybrid satırı farklı embedding koşusuyla kıyas içerir; saf düzeltme etkisi yukarıdaki ayrı kontroldedir.

| K | Hybrid’in kıyaslandığı kol | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | yok |
| 3 | BM25 | PC15 | yok |
| 3 | Önceki hybrid | yok | yok |
| 5 | Dense | yok | yok |
| 5 | BM25 | PC15 | yok |
| 5 | Önceki hybrid | yok | yok |
| 10 | Dense | yok | PC37 |
| 10 | BM25 | yok | yok |
| 10 | Önceki hybrid | yok | yok |

### Yeni koşu: D03

Sorgu: Haberlerin dil modellerinin eğitiminde görülmüş olma ihtimalini azaltmak için hangi tarih aralığı seçildi ve bu seçimin gerekçesi nedir?

Referans: PC43, PC44.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Medyan top-5 (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 1.0000 | 1.0000 | 1.0000 | PC44, PC46, PC43, PC47, PC106 | 0.2011 |
| BM25 | 0.0000 | 0.0000 | 0.0000 | PC101, PC24, PC46, PC82, PC81 | 0.5388 |
| Hybrid | 0.0000 | 0.0000 | 1.0000 | PC46, PC82, PC101, PC81, PC61 | 0.7578 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC44, PC46, PC43 | PC44, PC46, PC43, PC47, PC106, PC04, PC45, PC16, PC82, PC100 |
| BM25 | PC101, PC24, PC46 | PC101, PC24, PC46, PC82, PC81, PC85, PC61, PC15, PC107, PC19 |
| Hybrid | PC46, PC82, PC101 | PC46, PC82, PC101, PC81, PC61, PC54, PC44, PC24, PC43, PC47 |

Hedef sıraları: dense 123 claim’in tamamında, BM25 pozitif sonuçlarda, hybrid iki ilk-20 listesinin birleşiminde.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC43 | 3 (ilk 5 içinde) | ilk 5 dışında; pozitif eşleşme yok | 9 (ilk 5 dışında) |
| PC44 | 1 (ilk 5 içinde) | ilk 5 dışında; pozitif eşleşme yok | 7 (ilk 5 dışında) |

Kazanç/kayıp sabit referans kanıtları üzerinde hesaplanır. Önceki hybrid satırı farklı embedding koşusuyla kıyas içerir; saf düzeltme etkisi yukarıdaki ayrı kontroldedir.

| K | Hybrid’in kıyaslandığı kol | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | PC43, PC44 |
| 3 | BM25 | yok | yok |
| 3 | Önceki hybrid | yok | yok |
| 5 | Dense | yok | PC43, PC44 |
| 5 | BM25 | yok | yok |
| 5 | Önceki hybrid | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | PC43, PC44 | yok |
| 10 | Önceki hybrid | yok | yok |

### Yeni koşu: D04

Sorgu: İlk üretim deneyinde en iyi 6 parça getirilir ve getirilen metnin toplam uzunluğu 2.048 tokenı aşmaz.

Referans: PC83.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Medyan top-5 (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 1.0000 | 1.0000 | 1.0000 | PC83, PC94, PC81, PC78, PC24 | 0.3443 |
| BM25 | 1.0000 | 1.0000 | 1.0000 | PC83, PC74, PC113, PC31, PC30 | 0.4875 |
| Hybrid | 1.0000 | 1.0000 | 1.0000 | PC83, PC81, PC113, PC78, PC31 | 0.6889 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC83, PC94, PC81 | PC83, PC94, PC81, PC78, PC24, PC113, PC96, PC37, PC112, PC82 |
| BM25 | PC83, PC74, PC113 | PC83, PC74, PC113, PC31, PC30, PC81, PC14, PC78, PC96, PC39 |
| Hybrid | PC83, PC81, PC113 | PC83, PC81, PC113, PC78, PC31, PC96, PC94, PC37, PC30, PC115 |

Hedef sıraları: dense 123 claim’in tamamında, BM25 pozitif sonuçlarda, hybrid iki ilk-20 listesinin birleşiminde.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC83 | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) |

Kazanç/kayıp sabit referans kanıtları üzerinde hesaplanır. Önceki hybrid satırı farklı embedding koşusuyla kıyas içerir; saf düzeltme etkisi yukarıdaki ayrı kontroldedir.

| K | Hybrid’in kıyaslandığı kol | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | yok |
| 3 | BM25 | yok | yok |
| 3 | Önceki hybrid | yok | yok |
| 5 | Dense | yok | yok |
| 5 | BM25 | yok | yok |
| 5 | Önceki hybrid | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | yok | yok |
| 10 | Önceki hybrid | yok | yok |

### Yeni koşu: D05

Sorgu: Alınan metinle beslenen GPT-4'ün başarısı, doğru kanıtın verildiği koşulla aynıdır.

Referans: PC89, PC91, PC94.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Medyan top-5 (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.3333 | 0.6667 | 1.0000 | PC94, PC63, PC19, PC97, PC91 | 0.2105 |
| BM25 | 0.3333 | 0.3333 | 0.3333 | PC94, PC97, PC42, PC57, PC21 | 0.4159 |
| Hybrid | 0.3333 | 0.3333 | 1.0000 | PC94, PC97, PC21, PC82, PC54 | 0.5890 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC94, PC63, PC19 | PC94, PC63, PC19, PC97, PC91, PC17, PC89, PC54, PC21, PC06 |
| BM25 | PC94, PC97, PC42 | PC94, PC97, PC42, PC57, PC21, PC100, PC82, PC99, PC03, PC105 |
| Hybrid | PC94, PC97, PC21 | PC94, PC97, PC21, PC82, PC54, PC19, PC91, PC89, PC56, PC49 |

Hedef sıraları: dense 123 claim’in tamamında, BM25 pozitif sonuçlarda, hybrid iki ilk-20 listesinin birleşiminde.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC89 | 7 (ilk 5 dışında) | 18 (ilk 5 dışında) | 8 (ilk 5 dışında) |
| PC91 | 5 (ilk 5 içinde) | 17 (ilk 5 dışında) | 7 (ilk 5 dışında) |
| PC94 | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) | 1 (ilk 5 içinde) |

Kazanç/kayıp sabit referans kanıtları üzerinde hesaplanır. Önceki hybrid satırı farklı embedding koşusuyla kıyas içerir; saf düzeltme etkisi yukarıdaki ayrı kontroldedir.

| K | Hybrid’in kıyaslandığı kol | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | yok |
| 3 | BM25 | yok | yok |
| 3 | Önceki hybrid | yok | yok |
| 5 | Dense | yok | PC91 |
| 5 | BM25 | yok | yok |
| 5 | Önceki hybrid | yok | yok |
| 10 | Dense | yok | yok |
| 10 | BM25 | PC89, PC91 | yok |
| 10 | Önceki hybrid | yok | yok |

### Yeni koşu: D06

Sorgu: What proportion of MultiHop-RAG questions require exactly two supporting pieces of evidence, and what is their count?

Referans: PC68, PC69.

| Yöntem | Recall@3 | Recall@5 | Recall@10 | Top-5 | Medyan top-5 (ms) |
|---|---:|---:|---:|---|---:|
| Dense | 0.5000 | 0.5000 | 0.5000 | PC69, PC109, PC66, PC108, PC64 | 0.2103 |
| BM25 | 0.5000 | 0.5000 | 0.5000 | PC68, PC108, PC109, PC66, PC67 | 0.4434 |
| Hybrid | 0.0000 | 0.5000 | 1.0000 | PC109, PC108, PC66, PC111, PC68 | 0.6515 |

| Yöntem | Top-3 | Top-10 |
|---|---|---|
| Dense | PC69, PC109, PC66 | PC69, PC109, PC66, PC108, PC64, PC111, PC70, PC65, PC03, PC01 |
| BM25 | PC68, PC108, PC109 | PC68, PC108, PC109, PC66, PC67, PC111, PC79, PC44, PC80, PC49 |
| Hybrid | PC109, PC108, PC66 | PC109, PC108, PC66, PC111, PC68, PC79, PC65, PC110, PC84, PC69 |

Hedef sıraları: dense 123 claim’in tamamında, BM25 pozitif sonuçlarda, hybrid iki ilk-20 listesinin birleşiminde.

| Hedef | Dense | BM25 | Hybrid |
|---|---|---|---|
| PC68 | 15 (ilk 5 dışında) | 1 (ilk 5 içinde) | 5 (ilk 5 içinde) |
| PC69 | 1 (ilk 5 içinde) | 25 (ilk 5 dışında) | 10 (ilk 5 dışında) |

Kazanç/kayıp sabit referans kanıtları üzerinde hesaplanır. Önceki hybrid satırı farklı embedding koşusuyla kıyas içerir; saf düzeltme etkisi yukarıdaki ayrı kontroldedir.

| K | Hybrid’in kıyaslandığı kol | Kazanılan kanıt | Kaybedilen kanıt |
|---:|---|---|---|
| 3 | Dense | yok | PC69 |
| 3 | BM25 | yok | PC68 |
| 3 | Önceki hybrid | yok | yok |
| 5 | Dense | PC68 | PC69 |
| 5 | BM25 | yok | yok |
| 5 | Önceki hybrid | yok | yok |
| 10 | Dense | PC68 | yok |
| 10 | BM25 | PC69 | yok |
| 10 | Önceki hybrid | PC69 | yok |

### Düzeltme sonrası yorum

Bu sekiz vakada yeni makro Recall@5 dense için %73,96, BM25 için %66,67 ve hybrid için %69,79 oldu. Hybrid’in önceki Recall@5 değeri de %69,79’du. Önceki dense/BM25 listeleri aynen tutularak yapılan ek kontrolde RRF sıra düzeltmesi hiçbir vakanın Recall@3/5/10 değerini veya top-5 ID kümesini değiştirmedi. Boş havuz düzeltmesi bu dolu corpus ölçümlerini etkilemez.

Yeni embedding koşusunda hybrid Recall@3 %54,17’den %41,67’ye, Recall@10 %90,63’ten %96,88’e değişti. D01’de PC75’in dense sırası 9’dan 10’a, hybrid sırası 3’ten 4’e kaydı; top-3 kanıtı kayboldu, top-5’te korundu. D06’da PC69 hybrid’de 11’den 10’a gelerek top-10’a girdi. Sabit eski listelerle bu değişimler oluşmadığından bunlar yalnızca RRF düzeltmesinin kazanımı/kaybı olarak sunulamaz; yeniden üretilen embedding’lerle aday sıraları da değişmiştir.

Yeni top-5’te dense’e göre D01’de PC75 kazanıldı; D03’te PC43/PC44 ve D05’te PC91 kaybedildi. D06’da PC68 kazanılırken PC69 kaybedildi: Recall@5 aynı kalsa da yaklaşık oran bilgisi, kesin oran ve sorgu sayısı bilgisinin yerini aldı. H01, C01, D02 ve D04’te dense’e göre referans kanıt kümesi değişmedi. Bütün K bütçelerindeki kazanç/kayıplar sorgu tablolarında ayrı gösterilmiştir.

Sıra başlangıcı düzeltmesi RRF puanını tanımıyla uyumlu yapar; boş havuz düzeltmesi ise boş girişteki çalışma hatasını giderir. Bunlar hybrid’in her sorguda daha çok kanıt getireceği anlamına gelmez. Top-5 bütçesinin ve iki listede bulunmanın yarattığı sıralama etkisi devam eder. D05’te iddiaya karşı çıkan kanıtlar da alakalı sayılmıştır. C01’de PC32/PC69’un tanım/dağılım bilgisi getirdiği, özgül 20 aday → reranker → top-K mimarisi için PC78’in doğrudan dayanak olduğu kaynak değerlendirmesi değişmez. Sonuçlar bu tek makale ve sekiz geliştirme vakasıyla sınırlıdır; comparator çalıştırılmadı.

Koşu sonu referans SHA-256: `196b840834a91f50f4dd19ad7386d319f097f41b16ed8eeb94f18073813c6d91`.

## Dense ve hybrid top-5: comparator etkisi

Bu bölüm, düzeltmelerden sonraki kayıtlı top-5 listelerinin comparator kararına etkisini inceler. Yeni embedding veya retrieval çalıştırılmadı. Dört gerçek comparator çağrısı yapıldı; her kol bir kez çalıştırıldı, otomatik retry yoktu.

### Çağrı öncesinde kaydedilen seçim

Seçim ve gönderilecek mesajlar `reports/hybrid-comparator-case-selection.json` dosyasına çağrılardan önce kaydedildi. Dosyanın SHA-256 değeri: `6d2e51dc20e214ac6547d9671cff4dd3b9554bf9a885268751c9963429408486`. Bu kayıt sekiz vakanın tamamının aday listelerini, hesaplanan Recall@5 farklarını, seçim kuralını, beşer adayın metinlerini, kaynak bağlamını ve prompt özetlerini içerir.

Seçim kuralı: hybrid Recall@5 eksi dense Recall@5 farkının en büyük pozitif ve en büyük negatif olduğu birer vaka; eşitlikte vaka ID’si. Hesaplar yuvarlatılmış tablodaki oranlardan değil, sabit referans ID’leri ile kayıtlı top-5 ID’lerinin kesişiminden yapıldı.

| Vaka | Dense Recall@5 | Hybrid Recall@5 | Fark | Seçim |
|---|---:|---:|---:|---|
| H01 | 1.0000 | 1.0000 | 0 | — |
| C01 | 1.0000 | 1.0000 | 0 | — |
| D01 | 0.0000 | 1.0000 | +1.0000 | En büyük kazanç |
| D02 | 0.7500 | 0.7500 | 0 | — |
| D03 | 1.0000 | 0.0000 | -1.0000 | En büyük kayıp |
| D04 | 1.0000 | 1.0000 | 0 | — |
| D05 | 0.6667 | 0.3333 | -0.3333 | — |
| D06 | 0.5000 | 0.5000 | 0 | — |

Kaynak seçimde yalnızca bu raporun **“İki hata düzeltildikten sonraki sabit referans koşusu”** bölümündeki listeler kullanıldı; düzeltme öncesi ham sonuç JSON’undaki listeler kullanılmadı. Sabit retrieval referansı değişmedi: `reports/hybrid-retrieval-reference.json`, SHA-256 `196b840834a91f50f4dd19ad7386d319f097f41b16ed8eeb94f18073813c6d91`.

### Comparator’a verilen değerlendirme birimleri

D01 ve D03 geliştirme sorguları soru biçimindedir. Mevcut `compare_unit` yalnızca hypothesis ve contribution_claim türlerini desteklediği için, soru kapsamına karşılık gelen aşağıdaki doğrulanabilir hipotezler seçim kaydında **çağrılardan önce** sabitlendi. İki kol aynı hipotez metnini aldı. Orijinal sorgular, ProjectUnit kayıtları ve referans etiketleri değiştirilmedi; H101/H103 yalnızca bu değerlendirmede oluşturulan, origin=inferred birimleridir.

- **D01 → H101:** Geri getirme deneyinde bge-large-en-v1.5 modeli test edilmiştir ve bu modelin Hits@10 sonuçları reranker olmadan ve reranker ile ayrı ayrı raporlanmıştır.
- **D03 → H103:** Haberlerin dil modellerinin eğitiminde görülmüş olma ihtimalini azaltmak amacıyla bilgi tabanındaki haberler 26 Eylül 2023 ile 26 Aralık 2023 arasından seçilmiştir.

Bu nedenle comparator sonuçları özgün soruya üretilmiş serbest yanıtların puanı değil, bu önceden açıklanmış hipotezlere verilen stance/setting kararlarıdır.

### Sabit koşullar ve komutlar

- Model: `qwen3.8-flash-next`; ayarlar: `{"thinking": false, "temperature": 0}`; timeout: 600 sn.
- Mevcut `compator.build_comparison_messages` ve `compator.compare_unit` aynen kullanıldı. Her vakada system prompt ve UNIT_TEXT iki kolda aynıydı; adaylar ve bunlara bağlı kaynak bağlamı değişti. Tam mesajların SHA-256 değerleri seçim ve sonuç JSON’larında kayıtlıdır.
- Kaynak bağlamı kuralı mevcut `scripts/run_comparison_example.py:build_source_context` fonksiyonudur: her adayın Evidence.block_id blokları kaynak sırasıyla tam verilir; tabloların başlık ve sütunları korunur. Farklı adaylar aynı bloğu paylaşıyorsa blok promptta yinelenebilir. Beş aday sınırı, yalnızca beş bağımsız cümleye erişim demek değildir.
- Her kolda tam beş benzersiz aday kullanıldı. Aday sırası kayıtlı listelerle aynı tutuldu. Yeni embedding çağrısı: **0**; gerçek comparator çağrısı: **4/4 başarılı**.
- Ham model yanıtı ve istemci tarafından bağlanmış sonuç ayrı saklandı. Kullanılan ID’lerin aday kümesi içinde olduğu ve Evidence alıntılarının kaynak blok/ofsetleriyle eşleştiği denetlendi. Bu biçimsel kontroller, alıntının iddiayı anlamsal olarak desteklediğini garanti etmez; aşağıdaki inceleme bu ayrımı korur.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/run_hybrid_comparator_evaluation.py prepare
.\.venv\Scripts\python.exe -B -X utf8 scripts/run_hybrid_comparator_evaluation.py run --plan-sha256 6d2e51dc20e214ac6547d9671cff4dd3b9554bf9a885268751c9963429408486
```

Plan yeniden yazılmaz; sonuç dosyası varsa betik yeniden çağrı yapmayı reddeder. Ham yanıtlar, kullanılan kanıtlar, tokenlar ve süreler `reports/hybrid-comparator-results.json` dosyasındadır. Dört çağrının toplamı 9.653 giriş tokenı, 735 çıkış tokenı ve 30,566 sn’dir. Süreler comparator çağrısını ve sonuç bağlamayı kapsar; embedding/retrieval süresi içermez. Her kol için tek ölçüm vardır; gecikme farkı genellenemez.

### Sonuç tablosu

| Vaka | Kol | Etiket | setting_match (sonuç) | Kullanılan kanıt ID’leri | Giriş / çıkış tokenı | Süre (sn) |
|---|---|---|---|---|---:|---:|
| D01 | Dense | supports | same | PC77, PC92, PC93 | 3324 / 219 | 9.193 |
| D01 | Hybrid | supports | same | PC75, PC77, PC92, PC79 | 2893 / 183 | 6.692 |
| D03 | Dense | supports | same | PC44, PC43 | 1710 / 151 | 3.288 |
| D03 | Hybrid | not_addressed | null | yok | 1726 / 182 | 11.393 |

D03 hybrid’in **ham** yanıtında setting_match=`unclear` idi. Mevcut comparator, yokluk etiketlerinde bunu sözleşme gereği `null` yapar ve gerekçeye beş adayla sınırlı ön değerlendirme açıklamasını ekler. Bu, yeni bir model kararı veya bu deneyde yapılmış üretim değişikliği değildir. verification ve second_pass bütün kollarda `not_run` kaldı; aşağıdaki kaynak incelemesi ayrı bir LLM/verifier çağrısı değildir.

### D01: retrieval kazancı, etiket değişimi getirmedi

| Kol | Kayıtlı top-5 | Verilen özgün kaynak blokları |
|---|---|---|
| Dense | PC92, PC77, PC79, PC81, PC93 | p6-b5, p6-b7, p6-b9, p7-b1 |
| Hybrid | PC92, PC77, PC84, PC75, PC79 | p6-b5, p6-b7, p6-b10, p7-b1 |

Hybrid PC75/PC84’ü ekledi, PC81/PC93’ü çıkardı. Sabit referansın tek hedefi PC75 idi; bu yüzden claim düzeyindeki Recall@5 0 → 1 oldu. Ancak iki kol da p6-b5’teki model listesine ve p7-b1’deki tam Table 5’e erişti: dense, PC77 üzerinden modelin test edildiği paragrafı; PC92/PC93 üzerinden de başka modele ait satır dahil tam tabloyu gördü. Hybrid’in eklediği PC75 böylece yeni bir kaynak bloğu getirmedi; ilgili bilgiyi daha doğrudan bir claim ID’sine bağladı.

**Dense gerekçesi:** PC77’nin modelin test edildiğini belirttiğini, PC92/PC93’ün Table 5 verilerinde bge-large-en-v1.5 için Hits@10=0.6718 ve 0.7183’ü doğruladığını söyledi.

**Hybrid gerekçesi:** PC75/PC77’yi modelin testi ve reranker kullanımı için, PC92/PC79’u aynı sayısal sonuçlar için dayanak gösterdi.

Kaynak denetimi:

- **Etiket ve setting_match:** İki kolun `supports / same` kararı, verilen tam kaynak bağlamıyla uyumludur. p6-b5 modelin test edildiğini açıkça listeler. p7-b1’deki bge-large-en-v1.5 satırında Without Reranker Hits@10 **0.6718**, With bge-reranker-large Hits@10 **0.7183** bulunur. Buradaki same, model ve raporlama koşullarına ilişkindir; aynı başlangıç aday havuzunun kontrol edildiği sonucunu içermez.
- **Dense kanıt ID’leri:** PC77’nin kayıtlı alıntısı yalnızca reranker modülünün eklendiğini söyler; bge-large-en-v1.5’in test edildiği liste onun tam kaynak bağlamının başka bir cümlesindedir. PC92 voyage-02 satırıdır; PC93 jina satırıdır. Bu iki kayıtlı alıntı bge-large-en-v1.5’in sayısal sonuçlarını doğrulamaz. Sonuç tam bağlamla doğru olsa da gerekçe claim ID’si ile bağlam bilgisini birbirine karıştırmıştır.
- **Hybrid kanıt ID’leri:** PC75 modelin test edildiğine doğrudan, doğru dayanak sağlar; bu, kanıt izlenebilirliğinde kısmi iyileşmedir. PC77 reranker kullanımını destekler. Fakat PC92 voyage-02 satırıdır; PC79 ise genel retrieval güçlüğü ve en yüksek skorlarla ilgili metindir. Bunlar bge-large-en-v1.5’in 0.6718/0.7183 değerlerini taşımaz. Sayısal sonucun claim ID’sine yanlış bağlanması hybrid’de de sürmüştür.
- **Çıkarım kapsamı:** bge modelinin sayısal satırı önceden ayrı bir PaperClaim olarak çıkarılmamıştı. Referansta bu eksiklik retrieval kaybı sayılmamıştı; comparator tam tabloyu görünce bu bilgiyi kullanabildi. Bu gözlem referans etiketlerini değiştirme gerekçesi yapılmadı.

**Karar etkisi:** Sıralama ve claim Recall’u değişti, fakat etiket ve setting_match değişmedi. Tam bağlam üzerinden verilen kararın doğruluğu aynı kaldı; hybrid’in PC75 kazancı doğrudan model-listesi kanıtı sağladı, ancak sayısal dayanak hatasını çözmedi. Bu vakada nihai karar kalitesinde ölçülmüş bir artış yoktur. Hybrid daha az giriş tokenı kullandı; aynı blokların aday başına yinelenebilmesi nedeniyle bunu yalnızca retrieval kalitesine bağlayamayız.

### D03: kaybedilen kaynak bloğu kararın kapsanmasını düşürdü

| Kol | Kayıtlı top-5 | Verilen özgün kaynak blokları |
|---|---|---|
| Dense | PC44, PC46, PC43, PC47, PC106 | p4-b5, p4-b7, p8-b4 |
| Hybrid | PC46, PC82, PC101, PC81, PC61 | p4-b7, p5-b4, p6-b9, p7-b5 |

Hybrid PC82/PC101/PC81/PC61’i ekledi; PC44/PC43/PC47/PC106’yı çıkardı. Kaybedilen iki referans kanıtı PC43 ve PC44’tür. İkisi de p4-b5’e bağlı olduğundan bu ikisinin kaybı tarih aralığı ile seçim gerekçesini taşıyan bloğu tamamen kaldırdı. Eklenen adaylar deney ayarlarını, LLM muhakeme sınırlarını ve null sorguları anlatıyor; haberlerin tarih aralığını vermiyor.

**Dense gerekçesi:** Makalenin 26 Eylül–26 Aralık 2023 tarih aralığını ve eğitim verisiyle örtüşme ihtimalini azaltma amacını açıkça belirttiğini söyledi; PC44/PC43’ü kullandı.

**Hybrid gerekçesi:** Verilen adayların hiçbirinin seçim zaman aralığını veya eğitim verisiyle çakışmayı önleme stratejisini belirtmediğini, bu aday kümesi kapsamında hipotezin ne desteklendiğini ne de çürütüldüğünü söyledi; kanıt ID’si döndürmedi.

Kaynak denetimi:

- **Dense:** `supports / same`, gerekçe ve kullanılan ID’ler uyumlu. PC43’ün p4-b5 alıntısı iki tarihi, PC44’ün alıntısı bilgi kesim tarihi ve eğitimde görülme ihtimalini azaltma amacını taşır. Kaynak, yazarların seçim gerekçesini verir; haberlerin hiçbir modelin eğitiminde bulunmadığının bağımsız garantisi olarak yorumlanmadı.
- **Hybrid:** `not_addressed`, verilen beş aday ve bağlamıyla sınırlı tutulduğunda temkinli ve doğru bir çekimserliktir. Model kanıt yokken supports/contradicts uydurmadı; istemci de yokluk kapsamını belirginleştirdi. Ancak makalenin tamamı için aynı yokluk hükmü yanlış olurdu: p4-b5’te doğrudan dayanak var. Dolayısıyla comparator’ın mevcut girdisine göre doğru çekimserliği, uçtan uca sistemin doğru kanıta ulaşamadığı gerçeğini ortadan kaldırmaz.
- **Değişimin kaynağı:** Etiket `supports → not_addressed` oldu; `same → null` değişimi de yokluk sözleşmesini izledi. İlgili kaynak bloğunun PC43/PC44 ile birlikte kaybolması bu farkı açıklayan somut erişim değişimidir. Diğer adaylar, sıralama ve prompt uzunluğu da değiştiği ve tek çağrı yapıldığı için tek bir ID’ye izole nedensel etki atfedilmedi.

**Karar etkisi:** Hybrid güvenli bir çekimserlik verdi, fakat dense’in doğru ve kaynakla desteklenen kararını koruyamadı. Recall düşüşü bu vakada doğrudan kararın yanıtlanabilirliğine yansıdı. Daha fazla giriş tokenı ve daha uzun tek çağrı süresi de bu örnekte kaybı telafi etmedi.

### Bu geliştirme kümesi için karar

**Dense varsayılan kalsın; hybrid seçenek olarak tutulsun.** Üretim ayarı bu deneyde değiştirilmedi; bu bir seçim kararıdır.

Gerekçe: Sekiz geliştirme vakasında dense’in Recall@5 ortalaması %73,96, hybrid’in %69,79’du. Seçilen en büyük kazançta hybrid, ilgili model-listesi claim’ini getirdi fakat comparator’ın zaten erişebildiği tam kaynak bağlamı sayesinde etiket değişmedi; sayısal alıntı bağlama sorunu da sürdü. En büyük kayıpta ise hybrid doğrudan tarih/gerekçe kaynağını kaybederek desteklenebilir bir kararı çekimserliğe dönüştürdü. Bu iki uç vakada hybrid’i varsayılan yapmak için karar kalitesinde kazanç gösterilmedi.

Hybrid’in tam teknik terim eşleşmesinde PC75’i görünür kılması seçenek olarak değer taşır. Bunun her sorguda fayda sağlayacağı varsayılmamalı; mevcut sonuçlar tek makalenin sekiz geliştirme vakası ve bunlardan seçilmiş iki comparator vakasıyla sınırlıdır. Dört tekil çağrı güvenilirlik oranı veya genel model performansı tahmini değildir. Etiket doğruluğu, setting_match ve alıntı/ID dayanağı ayrı değerlendirildi; şema doğrulaması anlamsal doğrulama yerine sayılmadı.
