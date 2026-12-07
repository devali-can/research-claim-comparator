# Research Claim Comparator — Sözleşme Referansı (v0.1)

Bu belge `src/rcc/contracts/` altındaki her sınıfı, her alanı ve her değişmezi (invariant) tanımlar. Codex'e verilecek talimat en sonda (Bölüm 12).

**Okuma sırası:** Bölüm 1 (kurallar) → 3-7 (sınıflar) → 9 (çapraz kontroller) → 10 (testler). Tablolarda "Z" = zorunlu.

---

## 1. Genel kurallar

| Kural | Açıklama |
|---|---|
| Pydantic v2 | Tüm modeller `BaseModel`. |
| `extra="forbid"` | Fazladan alan hata verir. LLM'in uydurduğu alanlar sessizce geçmez. |
| `frozen=True` | Modeller değiştirilemez. Düzenleme = yeni nesne (proje için yeni `version`). |
| `str_strip_whitespace=True` | Metinlerin baş/son boşlukları temizlenir. |
| `Literal` kullan, `Enum` kullanma | JSON ve JSON Schema'da daha sade. |
| Zaman | `datetime`, her zaman timezone-aware UTC. |
| `schema_version` | Diske yazılan 4 üst düzey belgede (`ResearchProject`, `ParsedPaper`, `PaperClaimSet`, `ComparisonReport`) sabit alan: `"0.1"`. |
| Metin normalizasyonu | `source_text` ve blok metinleri **NFC** normalize, satır sonları `\n`. Türkçe karakterlerde (İ, ı, ş, ğ) NFC/NFD farkı ofsetleri kaydırır. |
| Ofset birimi | Python `str` indeksi, yani Unicode code point. JS tarafı (UTF-16) sonra dönüştürmeli. |
| Cross-object kurallar | Tek modelin göremeyeceği kurallar (ör. "bu block_id makalede var mı") `integrity.py` fonksiyonlarındadır, model validator'ında değil. |
| Sözleşme ≠ LLM çıktısı | LLM'e sözleşme modelleri verilmez. LLM için ayrı sade DTO'lar var (Bölüm 8). |

### ID kuralları

| Nesne | Biçim | Not |
|---|---|---|
| `project_id` | `^[a-z0-9][a-z0-9-]{2,63}$` | Kullanıcının seçtiği slug. |
| `ProjectUnit.id` | `RQ01`, `H01`, `M01`, `C01`, `EV01`, `SC01` | Önek tür belirler (aşağıda). Sayı en az 2 hane. |
| `paper_id` | PDF baytlarının SHA-256 hex'i | Aynı dosya = aynı ID. |
| `block_id` | `p{sayfa}-b{n}` (ör. `p3-b12`) | `n` sayfa içinde 1'den başlar. Aynı PDF için her parse'ta aynı üretilmeli. |
| `PaperClaim.id` | `PC01`, `PC02`, … | Bir `PaperClaimSet` içinde benzersiz. |
| `report_id` | `rpt_` + sha256(`project_id`, `version`, `paper_id`, `config_hash`) ilk 12 hex | Deterministik: aynı girdi ve konfigürasyon aynı ID. |

`ProjectUnit` öneki: `research_question→RQ`, `hypothesis→H`, `method→M`, `contribution_claim→C`, `evaluation→EV`, `scope→SC`.

---

## 2. Ortak türler (`common.py`)

### Literal tipleri

| Ad | Değerler |
|---|---|
| `Language` | `tr`, `en`, `other` |
| `UnitType` | `research_question`, `hypothesis`, `method`, `contribution_claim`, `evaluation`, `scope` |
| `ProjectStatus` | `draft`, `approved` |
| `Origin` | `explicit`, `inferred`, `user_edited` |
| `BlockKind` | `paragraph`, `table`, `figure_caption`, `equation`, `list` |
| `ClaimType` | `research_question`, `method`, `finding`, `contribution`, `limitation`, `background` |
| `Attribution` | `own_result`, `cited_prior_work`, `background`, `unclear` |
| `Certainty` | `asserted`, `hedged`, `speculative` |
| `SectionRole` | `abstract`, `introduction`, `method`, `results`, `discussion`, `conclusion`, `other` |
| `MatchType` | `exact`, `fuzzy`, `none` |
| `SettingMatch` | `same`, `different`, `unclear` |
| `Verification` | `not_run`, `agrees`, `disputed`, `insufficient` |
| `SecondPass` | `not_run`, `confirmed`, `revised` |
| `CoordOrigin` | `bottom_left`, `top_left` |

### Etiket aileleri

| Ad | Etiketler |
|---|---|
| `StanceLabel` | `supports`, `contradicts`, `mixed`, `not_addressed` |
| `CoverageLabel` | `directly_addressed`, `partially_addressed`, `not_addressed` |
| `OverlapLabel` | `same`, `partial_overlap`, `different`, `not_addressed` |
| `NoveltyLabel` | `anticipated`, `partially_anticipated`, `not_anticipated` |

`ABSENCE_LABELS = {"not_addressed", "not_anticipated"}` (yokluk etiketleri). **[Açık]** `not_anticipated` ileride `no_evidence_found` olabilir. Tek yerde sabit tanımla ki yeniden adlandırmak kolay olsun.

### `SourceSpan`

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `start` | `int` | Z | `>= 0` |
| `end` | `int` | Z | `> start` |

Ofsetler `ResearchProject.source_text` içindedir.

### `RunMeta`

Bir pipeline aşamasının çalışma kaydı. Tekrarlanabilirlik ve maliyet ölçümünün temeli.

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `stage` | `Literal["project_parse","claim_extraction","comparison","verification","second_pass","report"]` | Z | Hangi aşama. |
| `provider` | `str \| None` | | LLM sağlayıcısı. |
| `model` | `str \| None` | | Model adı ve sürümü. **Deterministik aşamada `None`.** |
| `prompt_version` | `str \| None` | | Prompt dosyasının sürümü. |
| `taxonomy_version` | `str \| None` | | `taxonomy.yaml` sürümü. |
| `config_hash` | `str` | Z | Pipeline konfigürasyonunun (modeller, prompt sürümleri, eşikler) kanonik JSON'unun SHA-256'sı. |
| `pipeline_config` | `Literal["A","B","C"] \| None` | | Deney konfigürasyonu: A tüm makale, B tüm uyumlu claim'ler, C retrieval. |
| `llm_calls` | `int` | Z | `>= 0` |
| `cache_hits` | `int` | Z | `>= 0` ve `<= llm_calls` |
| `input_tokens` | `int` | Z | `>= 0` |
| `output_tokens` | `int` | Z | `>= 0` |
| `cost_usd` | `float \| None` | | `>= 0` |
| `latency_ms` | `int` | Z | `>= 0` |
| `started_at` | `datetime` | Z | UTC. |

Kural: `model is None` ise `llm_calls == 0`.

### `IntegrityIssue` (çapraz kontrol sonucu)

| Alan | Tip | Z | Anlamı |
|---|---|---|---|
| `code` | `str` | Z | Makine okunur kod, ör. `BLOCK_NOT_FOUND`. |
| `location` | `str` | Z | Sorunun yeri, ör. `results[2].evidence[0]`. |
| `message` | `str` | Z | İnsan okunur açıklama. |
| `severity` | `Literal["error","warning"]` | Z | |

---

## 3. Proje sözleşmeleri (`project.py`)

### `ProjectUnit`

Kullanıcının fikrinden çıkarılmış tek bir karşılaştırılabilir birim.

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `id` | `str` | Z | Önek `type` ile uyumlu olmalı (Bölüm 1). |
| `type` | `UnitType` | Z | |
| `text` | `str` | Z | Boş olamaz, `<= 1000` karakter. Kullanıcının ifadesine mümkün olduğunca sadık. |
| `span` | `SourceSpan \| None` | | `origin == "explicit"` ise **zorunlu**. `inferred` ise `None` olabilir. |
| `origin` | `Origin` | Z | `explicit`: metinde açıkça var. `inferred`: LLM çıkarım yaptı (onayda vurgulanır). `user_edited`: kullanıcı değiştirdi veya ekledi. |

### `ResearchProject`

Kalıcı olarak saklanan, kullanıcı tarafından onaylanabilen proje. (`ProjectParseResult` aşağıda.)

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `schema_version` | `str` | Z | `"0.1"` |
| `project_id` | `str` | Z | Slug (Bölüm 1). |
| `version` | `int` | Z | `>= 1`. Her düzenlemede artar. |
| `language` | `Language` | Z | |
| `title` | `str \| None` | | |
| `problem` | `str \| None` | | Araştırılan problem. Eksikse uydurulmaz, `None`. |
| `source_text` | `str` | Z | NFC normalize ham proje metni. `span`'lar buna göre. |
| `raw_text_hash` | `str` | Z | `source_text`'in SHA-256'sı. Validator: eşleşmezse hata. |
| `units` | `list[ProjectUnit]` | Z | ID'ler benzersiz. `approved` ise en az 1 `scope` olmayan birim. |
| `status` | `ProjectStatus` | Z | |
| `created_at` | `datetime` | Z | |
| `approved_at` | `datetime \| None` | | `status == "approved"` ise zorunlu, `draft` ise `None`. |

Model-level validator'lar: ID benzersizliği, `raw_text_hash` eşleşmesi, `explicit` birimlerin `span`'ının `[0, len(source_text)]` içinde olması, `approved` kuralları.
Metin benzerliği (birim `text`'i ile `span` dilimi arasında) bir **uyarı kontrolüdür**, `integrity.check_project` içindedir.

### `ProjectParseResult`

Project Parser'ın dönüşü.

| Alan | Tip | Z | Anlamı |
|---|---|---|---|
| `project` | `ResearchProject` | Z | Her zaman `status="draft"`. |
| `warnings` | `list[str]` | Z | "Metin çok kısa", "hipotez bulunamadı" vb. Boş liste olabilir. |
| `run_meta` | `RunMeta` | Z | `stage="project_parse"` |

---

## 4. Makale sözleşmeleri (`paper.py`)

### `BBox`

Sayfa üzerinde bir dikdörtgen. PDF viewer'da vurgu için.

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `page` | `int` | Z | `>= 1` |
| `x0`, `y0`, `x1`, `y1` | `float` | Z | `x0 < x1`, `y0 < y1` |
| `page_width`, `page_height` | `float` | Z | `> 0`. Koordinat dönüşümü için şart. |
| `coord_origin` | `CoordOrigin` | Z | PDF genelde `bottom_left`, web `top_left`. Belirtilmezse vurgular kayar. |

### `PaperBlock`

Makaleden çıkarılmış bir metin bloğu.

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `block_id` | `str` | Z | `p{sayfa}-b{n}` biçimi, sayfa kısmı `page` ile tutarlı. |
| `page` | `int` | Z | `>= 1` |
| `section_path` | `list[str]` | Z | Örn. `["3 Method","3.2 Training"]`. Bölüm bulunamazsa boş liste. |
| `kind` | `BlockKind` | Z | |
| `text` | `str` | Z | Boş olamaz, NFC normalize. |
| `in_references` | `bool` | Z | Referanslar bölümünden mi. İşaretlenir, atılmaz. |
| `boxes` | `list[BBox]` | Z | Bir blok birden fazla satıra/sütuna yayılabilir. Boş olabilir (konum alınamadıysa). |

### `ParsedPaper`

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `schema_version` | `str` | Z | `"0.1"` |
| `paper_id` | `str` | Z | PDF baytlarının SHA-256 hex'i. |
| `title` | `str \| None` | | |
| `abstract` | `str \| None` | | |
| `language` | `Language` | Z | |
| `page_count` | `int` | Z | `>= 1` |
| `blocks` | `list[PaperBlock]` | Z | `block_id`'ler benzersiz, en az 1 blok. |
| `parser` | `str` | Z | Ad ve sürüm, ör. `"docling==x.y"`. |
| `warnings` | `list[str]` | Z | "Tablo çıkarımı belirsiz", "iki sütun düzeni" vb. |

---

## 5. Kanıt ve claim sözleşmeleri (`evidence.py`, `claims.py`)

### `Evidence`

Makaleden birebir alıntı ve doğrulama sonucu. Rapora giren kanıt her zaman budur.

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `block_id` | `str` | Z | Alıntının geçtiği blok. |
| `page` | `int` | Z | Bloktan kopya (raporu tek başına okunur kılmak için). Tutarlılık `integrity`'de. |
| `section_path` | `list[str]` | Z | Bloktan kopya. |
| `quote` | `str` | Z | Boş olamaz, `<= 1200` karakter (bloğun tamamını dökmeyi engeller). |
| `quote_verified` | `bool` | Z | Kural: `quote_verified == (match_type != "none")`. |
| `match_type` | `MatchType` | Z | `exact`: normalize edilmiş metinde aynen. `fuzzy`: benzerlik eşiğin üstünde. `none`: bulunamadı. |
| `match_score` | `float \| None` | | `[0,1]`. `exact` ise `1.0`, `fuzzy` ise `(0,1)`, `none` ise `None` ya da düşük skor. |
| `quote_start`, `quote_end` | `int \| None` | | `block.text` içinde ofset. İkisi birlikte dolu ya da ikisi `None`. Dolu ise `start < end`. `match_type == "none"` ise ikisi de `None`. |
| `claim_id` | `str \| None` | | Kanıt bir `PaperClaim`'den geldiyse onun ID'si. A konfigürasyonunda (LLM alıntıyı kendisi yazar) `None`. |
| `attribution` | `Attribution \| None` | | `claim_id` doluysa claim'in değeriyle aynı olmalı (integrity). |

### `Conditions`

Bir bulgunun elde edildiği koşullar. `setting_match` kararının girdisi.

| Alan | Tip | Z | Anlamı |
|---|---|---|---|
| `domain_or_dataset` | `str \| None` | | Ör. "HotpotQA", "biyomedikal metin". |
| `model_or_scale` | `str \| None` | | Ör. "7B model", "n=120 katılımcı". |
| `setting_notes` | `str \| None` | | Diğer koşullar. |

### `PaperClaim`

Makaleden çıkarılmış tek iddialık yapılandırılmış claim.

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `id` | `str` | Z | `PC\d{2,}` |
| `type` | `ClaimType` | Z | |
| `text` | `str` | Z | Kısa, tek iddia, `<= 500` karakter. Karşılaştırma için normalize ifade, kanıt değildir. |
| `evidence` | `list[Evidence]` | Z | **En az 1 öğe ve hepsi `quote_verified=True`.** Doğrulanamayan claim üretilmez. |
| `attribution` | `Attribution` | Z | |
| `cited_refs` | `list[str]` | Z | Ham atıf işaretleri (`["[12]","Smith et al., 2020"]`). Boş olabilir. |
| `certainty` | `Certainty` | Z | |
| `conditions` | `Conditions \| None` | | Özellikle `finding` ve `method` için beklenir. |
| `section_role` | `SectionRole` | Z | Claim'in geçtiği bölümün rolü. |

### `SkippedSection`

| Alan | Tip | Z | Anlamı |
|---|---|---|---|
| `section` | `str` | Z | Bölüm adı. |
| `reason` | `str` | Z | Neden atlandı (ör. "referanslar", "çok kısa"). |

### `ExtractionCoverage`

Claim çıkarımının neyi taradığı. "Bulunamadı" sonuçlarının güvenilirliği buna bağlı.

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `sections_processed` | `list[str]` | Z | |
| `sections_skipped` | `list[SkippedSection]` | Z | |
| `blocks_total` | `int` | Z | `>= 0` |
| `blocks_considered` | `int` | Z | `>= 0`, `<= blocks_total` (referanslar hariç). |
| `claims_extracted` | `int` | Z | Tutulan claim sayısı. |
| `claims_dropped_unverified` | `int` | Z | Alıntısı doğrulanamadığı için atılan claim sayısı. Yüksekse prompt/parser sorunu işareti. |

### `PaperClaimSet`

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `schema_version` | `str` | Z | `"0.1"` |
| `paper_id` | `str` | Z | |
| `claims` | `list[PaperClaim]` | Z | ID'ler benzersiz. Boş olabilir (uyarıyla). |
| `coverage` | `ExtractionCoverage` | Z | `claims_extracted == len(claims)` |
| `run_meta` | `RunMeta` | Z | `stage="claim_extraction"` |

---

## 6. Karşılaştırma ve rapor sözleşmeleri (`comparison.py`)

### Ortak taban (`_UnitComparisonBase`)

Dört sonuç sınıfı bu alanları paylaşır.

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `unit_id` | `str` | Z | `ProjectUnit.id` |
| `rationale` | `str` | Z | Boş olamaz. LLM yorumu ("AI yorumu" olarak gösterilir). |
| `evidence` | `list[Evidence]` | Z | Kural R1, R2 aşağıda. |
| `verification` | `Verification` | Z | Semantik doğrulayıcının kararı. `not_run`: çalışmadı. `agrees`: kanıt etiketi destekliyor. `disputed`: doğrulayıcı katılmıyor (etiket değiştirilmez). `insufficient`: karar vermek için kanıt yetersiz. |
| `verification_note` | `str \| None` | | `verification == "disputed"` ise zorunlu. |
| `second_pass` | `SecondPass` | Z | `not_run`: uygulanmadı. `confirmed`: ham blok taramasından sonra yokluk etiketi doğrulandı. `revised`: tarama sonrası etiket değişti. |
| `notes` | `list[str]` | Z | Belirsizlik, parser uyarısı, "incelemeye açık" gibi serbest notlar. |

**Doğrulama kuralları (taban sınıfta):**

| Kural | İçerik |
|---|---|
| R1 | `relation` yokluk etiketi değilse en az bir `Evidence` olmalı ve en az biri `quote_verified=True`. |
| R2 | `relation == "mixed"` ise en az 2 `Evidence`. |
| R3 | Yokluk etiketlerinde `setting_match` `None` olmalı. |
| R4 | `second_pass == "confirmed"` ise `relation` yokluk etiketi olmalı. |
| R5 | `verification == "disputed"` ise `verification_note` dolu. |

### `HypothesisResult`

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `unit_type` | `Literal["hypothesis"]` | Z | Ayırt edici (discriminator). |
| `relation` | `StanceLabel` | Z | |
| `setting_match` | `SettingMatch \| None` | | Bulgu hipotezle aynı koşullarda mı elde edilmiş. |

### `CoverageResult`

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `unit_type` | `Literal["research_question"]` | Z | |
| `relation` | `CoverageLabel` | Z | |

### `MethodResult`

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `unit_type` | `Literal["method","evaluation"]` | Z | |
| `relation` | `OverlapLabel` | Z | |

### `ContributionResult`

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `unit_type` | `Literal["contribution_claim"]` | Z | |
| `relation` | `NoveltyLabel` | Z | |
| `setting_match` | `SettingMatch \| None` | | |

### `UnitComparison`

Sınıf değil, birleşik tip:

```python
UnitComparison = Annotated[
    HypothesisResult | CoverageResult | MethodResult | ContributionResult,
    Field(discriminator="unit_type"),
]
```

Bu sayede `unit_type="method"` ile `relation="supports"` gibi yanlış aile kombinasyonları şema doğrulamasında reddedilir. Listeyi doğrulamak için `TypeAdapter` kullan.

### `ComparisonReport`

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `schema_version` | `str` | Z | `"0.1"` |
| `report_id` | `str` | Z | Deterministik (Bölüm 1). |
| `project_id` | `str` | Z | |
| `project_version` | `int` | Z | |
| `paper_id` | `str` | Z | |
| `taxonomy_version` | `str` | Z | |
| `scope_statement` | `str` | Z | Boş olamaz. Varsayılan: "Bu değerlendirme yalnızca incelenen makaleye göre yapılmıştır; araştırmanın genel özgünlüğü hakkında hüküm içermez." |
| `results` | `list[UnitComparison]` | Z | `unit_id`'ler benzersiz. |
| `paper_coverage` | `ExtractionCoverage \| None` | | Rapora gömülü tarama kapsamı. `not_addressed` / `not_anticipated` sonuçlarının güvenilirliğini gösterir. |
| `stage_meta` | `list[RunMeta]` | Z | Aşama başına bir kayıt (birden fazla model kullanılabildiği için liste). |
| `created_at` | `datetime` | Z | |

---

## 7. Eval ve taksonomi dosyası sözleşmeleri (`gold.py`, `taxonomy.py`)

### `GoldLabel`

Elle etiketlenmiş tek eval örneği (JSONL'de satır başına bir tane).

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `item_id` | `str` | Z | Benzersiz. |
| `project_id` | `str` | Z | |
| `project_version` | `int` | Z | |
| `paper_id` | `str` | Z | |
| `unit_id` | `str` | Z | |
| `unit_type` | `UnitType` | Z | `scope` olamaz. |
| `relation` | `str` | Z | Validator: `unit_type`'ın ailesine ait bir etiket olmalı. |
| `setting_match` | `SettingMatch \| None` | | Yokluk etiketinde `None`. |
| `evidence_block_ids` | `list[str]` | Z | Etikete dayanak bloklar. Yokluk etiketlerinde boş olabilir, diğerlerinde en az 1. |
| `annotator_id` | `str` | Z | Cohen's kappa için hangi etiketleyici olduğu. |
| `annotated_at` | `datetime` | Z | |
| `notes` | `str \| None` | | |

### `TaxonomyEntry` ve `Taxonomy` (`taxonomy.yaml` yükleyicisi)

`TaxonomyEntry`:

| Alan | Tip | Z | Anlamı |
|---|---|---|---|
| `name` | `str` | Z | Etiket adı. |
| `family` | `Literal["stance","coverage","overlap","novelty"]` | Z | |
| `definition` | `str` | Z | Boş olamaz. |
| `examples` | `list[str]` | Z | En az 1 örnek. |
| `counter_examples` | `list[str]` | Z | Boş olabilir. Etiketlenmemesi gereken sınır vakaları. |

`Taxonomy`:

| Alan | Tip | Z | Kural / anlamı |
|---|---|---|---|
| `version` | `str` | Z | `RunMeta.taxonomy_version` ve rapor bunu taşır. |
| `entries` | `list[TaxonomyEntry]` | Z | `(family, name)` benzersiz. |

Yardımcı fonksiyon `assert_taxonomy_matches_contracts(taxonomy)`: her ailenin etiket kümesi, `StanceLabel`/`CoverageLabel`/`OverlapLabel`/`NoveltyLabel` Literal'larıyla birebir aynı olmalı. Aksi halde test düşer (YAML ve kod ayrışmaz).

---

## 8. LLM çıktı DTO'ları (`llm_io.py`)

**Neden ayrı?** (1) LLM'ler güvenilir karakter ofseti üretemez, kod hesaplamalı. (2) Birçok sağlayıcının yapılandırılmış çıktı özelliği karmaşık `oneOf`/discriminated union'ları iyi desteklemez. (3) LLM'in doğrulanmış alanları (ör. `quote_verified`) kendisinin doldurması hatadır. DTO'lar sade tutulur, sonra kod sözleşme nesnelerine çevirir.

### Project Parser

`ExtractedUnit`:

| Alan | Tip | Anlamı |
|---|---|---|
| `type` | `UnitType` | |
| `text` | `str` | Birimin metni. |
| `source_quote` | `str \| None` | Kaynak metinden birebir alıntı. Yoksa çıkarımdır. |
| `inferred` | `bool` | LLM çıkarım mı yaptı. |

`ProjectParserOutput`: `title: str | None`, `problem: str | None`, `units: list[ExtractedUnit]`.

**Kod yapar:** `source_quote`'u `source_text` içinde bulur → `SourceSpan` hesaplar → `origin` atar (`source_quote` bulunduysa ve `inferred=False` ise `explicit`, aksi `inferred`) → ID üretir. Bulunamayan `source_quote` varsa birim `inferred` olarak işaretlenir ve uyarı yazılır.

### Claim Extractor

`ExtractedClaim`: `type: ClaimType`, `text: str`, `block_id: str`, `quote: str`, `attribution: Attribution`, `cited_refs: list[str]`, `certainty: Certainty`, `conditions: Conditions | None`, `section_role: SectionRole`.

`ClaimExtractorOutput`: `claims: list[ExtractedClaim]`.

**Kod yapar:** `quote`'u `block_id`'li bloğun metninde arar → `Evidence` üretir (`match_type`, ofset, `quote_verified`) → doğrulanamayanı atar ve `claims_dropped_unverified`'ı artırır → ID üretir.

### Comparator

`ComparatorOutput`: `unit_id: str`, `relation: str`, `setting_match: SettingMatch | None`, `supporting_claim_ids: list[str]`, `rationale: str`.

**Kod yapar:** `relation`'ın birim türünün ailesine ait olduğunu doğrular → `supporting_claim_ids`'den `Evidence` listesini programatik toplar (alıntıyı LLM yazmaz) → `UnitComparison` üretir. A konfigürasyonu için ayrı bir DTO gerekir (LLM alıntıyı kendisi yazar), A'ya geçildiğinde tanımlanacak.

### Verifier

`VerifierOutput`: `verdict: Literal["agrees","disputed","insufficient"]`, `note: str`.

---

## 9. Çapraz kontroller (`integrity.py`)

Hepsi `list[IntegrityIssue]` döndürür. Hata varsa pipeline durur, uyarılar rapora `notes`'a girer.

| Fonksiyon | Kontroller |
|---|---|
| `check_project(project)` | Birim `text`'i ile `span` dilimi benzerliği (düşükse `warning`). `explicit` birim için `span` dilimi boş değil. |
| `check_claims(claim_set, paper)` | Her `Evidence.block_id` makalede var. `page` ve `section_path` bloğunkiyle aynı. `quote_start/end` varsa `block.text[start:end]` alıntıyla (normalize edilmiş hâliyle) eşleşiyor. Kanıt bloğu `in_references=False`. `claim_set.paper_id == paper.paper_id`. |
| `check_report(report, project, paper, claim_set=None)` | `project_id`/`project_version`/`paper_id` eşleşiyor. `results` tam olarak `scope` olmayan birimleri kapsıyor (eksik ve fazla yok). Her sonucun `unit_type`'ı projedeki birimin `type`'ıyla aynı. Her kanıtın bloğu var, `page`/`section_path` eşleşiyor. `claim_id` verilmişse claim var ve `attribution` claim'inkiyle aynı. |

---

## 10. Kabul testleri (Codex'in yazması gereken testler)

| # | Test |
|---|---|
| 1 | Her üst düzey model JSON'a yazılıp geri okununca eşit çıkar (gidiş-dönüş). |
| 2 | Her modelden `model_json_schema()` hatasız üretilir. |
| 3 | `extra` alan verilince `ValidationError`. |
| 4 | `ProjectUnit`: yanlış önek (`type="hypothesis"`, `id="RQ01"`) reddedilir. |
| 5 | `ProjectUnit`: `origin="explicit"` ve `span=None` reddedilir. |
| 6 | `ResearchProject`: yanlış `raw_text_hash`, yinelenen birim ID'si, span sınır dışı reddedilir. |
| 7 | `ResearchProject`: `approved` iken yalnızca `scope` birimi varsa reddedilir. |
| 8 | `Evidence`: `quote_verified` ile `match_type` tutarsızlığı reddedilir. Tek başına `quote_start` reddedilir. |
| 9 | `PaperClaim`: boş `evidence` ve doğrulanmamış kanıt reddedilir. |
| 10 | `UnitComparison`: `unit_type="method"` + `relation="supports"` reddedilir. |
| 11 | R1: `supports` + boş `evidence` reddedilir. `not_addressed` + boş `evidence` geçer. |
| 12 | R2: `mixed` + tek kanıt reddedilir. |
| 13 | R3-R5 için birer ihlal ve birer geçerli örnek. |
| 14 | `RunMeta`: `model=None` iken `llm_calls>0` reddedilir. `cache_hits>llm_calls` reddedilir. |
| 15 | `BBox`: `x0>=x1` ve eksik `coord_origin` reddedilir. |
| 16 | `GoldLabel`: aile dışı etiket reddedilir. |
| 17 | `assert_taxonomy_matches_contracts`: eksik/fazla etiket olan YAML'da düşer. |
| 18 | `integrity`: her fonksiyon için en az bir geçerli ve bir hatalı senaryo. |
| 19 | Türkçe karakterli (`İ`, `ı`, `ğ`) bir `source_text` üzerinde `span` dilimi doğru metni verir (NFC testi). |

---

## 11. Spec v0.1'den sapmalar (bilerek yapılanlar)

1. `ResearchProject`'e `source_text`, `created_at`, `approved_at` eklendi (`span` metin olmadan anlamsız).
2. `BBox`'a `coord_origin` eklendi.
3. `Evidence`'a `claim_id` ve `attribution` eklendi.
4. `verification` değerleri `passed/failed/not_run`'dan `not_run/agrees/disputed/insufficient`'e değişti. Alıntı başarısızlığı artık `Evidence` düzeyinde.
5. `UnitComparison`'a `second_pass`, `verification_note` eklendi.
6. Rapordaki tek `run_meta`, `stage_meta: list[RunMeta]` oldu (birden çok model). `RunMeta` ve `ExtractionCoverage` tam tanımlandı.
7. `CoverageResult` ve `ContributionResult` tanımlandı (önceden yoktu).
8. `schema_version`, `IntegrityIssue`, `GoldLabel`, `Taxonomy*` ve LLM çıktı DTO'ları eklendi.
9. `EmbeddingRecord` bu sürümde **yok**: retrieval hâlâ koşullu (A/B/C deneyi), gerekirse eklenecek.

---

## 12. Codex talimatı (kopyala-yapıştır)

```text
Görev: Research Claim Comparator projesi için Pydantic v2 sözleşme (contract) modellerini yaz.

Kaynak: ekteki contracts-reference.md. Bu belge tek doğruluk kaynağıdır.

Kurallar:
1. Python 3.11+, Pydantic v2. Paket yapısı:
   src/rcc/contracts/{common,project,paper,evidence,claims,comparison,gold,taxonomy,llm_io,integrity}.py
   tests/contracts/ altında testler.
2. Belgedeki sınıf ve alan adlarını AYNEN kullan. Alan ekleme, çıkarma, yeniden adlandırma yapma.
3. Tüm modellerde ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True).
4. Enum yerine Literal kullan. Etiket aileleri ve ABSENCE_LABELS common.py'de tek yerde tanımlı olsun.
5. Belgedeki her "Kural", "Validator" ve R1-R5 maddelerini model_validator/field_validator ile uygula.
   Çapraz-nesne kuralları (Bölüm 9) modellerde DEĞİL, integrity.py fonksiyonlarında olsun.
6. UnitComparison discriminated union'dır (discriminator="unit_type"). Doğrulama için TypeAdapter kullan.
7. Bölüm 10'daki 19 testin hepsini pytest ile yaz. Hepsi geçmeden bitti sayma.
8. ruff ve mypy (strict) temiz olmalı.
9. Belgede belirsiz ya da çelişkili bir nokta görürsen KENDİ KARARINI VERME: yazmayı durdur, soruyu listele.
10. Kapsam dışı: LLM çağrısı, parser, retrieval, CLI, API. Sadece sözleşmeler ve testleri.

Teslim: kod + test çıktısı + belirsiz bulduğun noktaların listesi.
```

---

## Bölüm 13 – Kararlar

Bu bölüm önceki bölümlerle çelişirse önceliklidir.

1. Kapsam yalnızca Bölüm 1–6 sözleşmeleridir. Bölüm 7–10, `IntegrityIssue`, gold, taksonomi, LLM DTO'ları, integrity ve kalıcı test dosyaları kapsam dışıdır. Kaynak belge, kullanıcının onayıyla kökteki `contracts-reference.md` dosyasıdır; kararlar da bu dosyaya eklenir.
2. Paket `rcc`, src layout ve Python 3.11+ kullanır. Çalışma zamanı bağımlılıkları `pydantic>=2` ve metin tabanlı yerel PDF ayrıştırma için `docling>=2.150,<3` olur. PDF ayrıştırmada OCR, LLM ve claim çıkarımı kullanılmaz. Tüm modeller `ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)` kullanır; etiket aileleri ve `ABSENCE_LABELS` yalnızca `common.py` içinde tanımlanır.
3. Normalizasyon dönüştürülmez, doğrulanır. `ResearchProject.source_text`, `PaperBlock.text` ve `Evidence.quote` ortak `NormalizedText` tipini kullanır; NFC olmayan veya `\r` içeren metin reddedilir. `source_text` ve blok `text` alanlarında baş/son boşlukları korunur; `strip()` sonrası boş metin reddedilir. Alıntı normalizasyon doğrulamasından sonra genel kurala göre strip edilir. Diğer string alanlar genel strip kuralına tabidir.
4. `raw_text_hash`, saklanan `source_text` değerinin strip edilmemiş UTF-8 baytlarının SHA-256 hash'idir. Span ofsetleri aynı ham metni kullanır. `paper_id`, `raw_text_hash` ve `config_hash` biçimi `^[0-9a-f]{64}$` olur.
5. Tüm datetime alanları ortak `UtcDatetime` tipini kullanır. Naive değerler reddedilir; timezone-aware değerler `astimezone(UTC)` ile UTC'ye çevrilir.
6. `comparison.py` içindeki saf `compute_report_id(project_id, project_version, paper_id, config_hash)` fonksiyonu `"\x1f".join([project_id, str(project_version), paper_id, config_hash])` ifadesinin UTF-8 baytlarının SHA-256 hash'inden ilk 12 hex karakteri alıp `rpt_` öneki ekler. `report_id` hem `^rpt_[0-9a-f]{12}$` biçimini hem hesaplanan değeri sağlamalıdır.
7. `config_hash` tüm pipeline konfigürasyonunun tek hash'idir. `ComparisonReport.stage_meta` en az bir kayıt içerir; tüm kayıtların `config_hash` değerleri aynıdır. Rapor kimliği `stage_meta[0].config_hash` ile doğrulanır.
8. `scope_statement` isteğe bağlıdır; gönderilmezse `DEFAULT_SCOPE_STATEMENT` kullanılır: "Bu değerlendirme yalnızca incelenen makaleye göre yapılmıştır; araştırmanın genel özgünlüğü hakkında hüküm içermez." Boş string reddedilir.
9. `match_score` için sayısal benzerlik eşiği tanımlanmaz. `exact` için skor zorunlu olarak `1.0`; `fuzzy` için zorunlu ve `0 < score < 1`; `none` için `None` veya `0 <= score < 1` olmalıdır. Benzerlik eşiğini pipeline konfigürasyonu belirler.
10. `UnitComparison`, `unit_type` discriminator'ına sahip birleşik tiptir. R1–R5 model doğrulayıcılarında uygulanır. Her model için geçerli örnek, kalıcı dosya oluşturmayan geçici bir kontrolle doğrulanır.
