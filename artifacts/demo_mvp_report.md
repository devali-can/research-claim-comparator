# Yerel Retrieval + Reranking MVP Demosu

**Mod:** TAM ÇEVRİMDIŞI; ağ erişimi engelli. EVREN isteği: 0.
**Vaka:** D05; **korpus:** 123 claim.

## Sorgu

Alınan metinle beslenen GPT-4'ün başarısı, doğru kanıtın verildiği koşulla aynıdır.

## Sistem ve süreler

- Embedding: `intfloat/multilingual-e5-small`
- Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
- max_length=512; nihai Top-K=5; puanlanan aday=25.

| Aşama | Süre (ms) |
|---|---:|
| Model yükleme | 10626.397 |
| Korpus embedding | 6373.574 |
| 1. aşama: sorgu embedding + tam sıralama | 68.945 |
| 2. aşama: reranking | 3380.898 |

## Referans metrikleri

R@3: 0.3333 -> 1.0000 (+0.6667)
R@5: 0.3333 -> 1.0000 (+0.6667)

## Önce / sonra Top-K karşılaştırması

| Sıra | Rerank Kapalı (e5-small) | Rerank@25 (e5-small + mmarco-mMiniLMv2) | Eski -> yeni (değişim) | Dense | Logit |
|---:|---|---|---|---:|---:|
| 1 | PC94 [GOLD] (dense=0.8947) | PC89 [GOLD] | 12 -> 1 (+11) | 0.8555 | 2.9484 |
| 2 | PC21 (dense=0.8814) | PC91 [GOLD] | 7 -> 2 (+5) | 0.8662 | 2.6173 |
| 3 | PC19 (dense=0.8814) | PC94 [GOLD] | 1 -> 3 (-2) | 0.8947 | 2.4661 |
| 4 | PC56 (dense=0.8777) | PC97 | 6 -> 4 (+2) | 0.8679 | 0.3632 |
| 5 | PC54 (dense=0.8743) | PC51 | 19 -> 5 (+14) | 0.8461 | -0.8206 |

Dense ve logit sütunları ikinci aşamadaki adayın skorlarıdır. İlk rerank havuzunun dışındaki adayların logiti 'puanlanmadı' olarak gösterilir.

## Top-K kaynak kanıtları

### 1. PC89 [GOLD] — 12 -> 1 (+11)

GPT-4 model achieves only 0.56 accuracy when using retrieved chunks, which is attributed to the retrieval component's failure in retrieving relevant evidences.

**Sayfa (page): 6**; **Bölüm:** 4 Benchmarking RAG system using MultiHop-RAG &gt; 4.2 Generation-related Task

> the response accuracy rate using the retrieved chunks is not satisfactory, with the state-of-theart GPT-4 model achieving only 0.56 accuracy. This is expected, because the retrieval component falls short in retrieving relevant evidences from the knowledge base.

### 2. PC91 [GOLD] — 7 -> 2 (+5)

When provided with ground-truth evidences, GPT-4 achieves an accuracy of 0.89, while Google-PaLM follows with an accuracy of 0.74.

**Sayfa (page): 6**; **Bölüm:** 4 Benchmarking RAG system using MultiHop-RAG &gt; 4.2 Generation-related Task

> GPT-4 achieves strong reasoning capability with an accuracy of 0.89, followed by the second-based LLM Google-PaLM with an accuracy of 0.74.

### 3. PC94 [GOLD] — 1 -> 3 (-2)

GPT-4'ün retrieved chunk koşuluyla %56, ground-truth chunk koşuluyla ise %89 üretim doğruluğu elde ettiği belirtilmiştir.

**Sayfa (page): 7**; **Bölüm:** 4 Benchmarking RAG system using MultiHop-RAG &gt; 4.2 Generation-related Task

> GPT-4                 |                         0.56 |                            0.89

### 4. PC97 — 6 -> 4 (+2)

GPT-4 ve Mixtral-8x7B-instruct modelleri, sorguların geri alınan metne dayanarak yanıtlanamayacağını belirlemede gösterdikleri için null sorgularda yüksek dayanıklılık sergilemiştir.

**Sayfa (page): 7**; **Bölüm:** 4 Benchmarking RAG system using MultiHop-RAG &gt; 4.2 Generation-related Task

> Both models show relatively high robustness on null queries, meaning they are generally good at determining when a query cannot be answered based on the retrieved text.

### 5. PC51 — 19 -> 5 (+14)

To address the inconsistency in linguistic structure, the authors employ GPT-4 to paraphrase the evidence into 'claims', using the original evidence and its context.

**Sayfa (page): 4**; **Bölüm:** 3 A Benchmarking Dataset: MultiHop-RAG &gt; 3.1 MultiHop-RAG Construction

> To address this, we employ GPT-4 to paraphrase the evidence, which we refer to as claims, given the original evidence and its context.

Gold işareti referansla alakalılığı gösterir. Bu demo comparator/LLM kararı üretmez.
