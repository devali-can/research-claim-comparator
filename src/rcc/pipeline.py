"""Doğrulanmış proje ve makale kayıtlarından karşılaştırma raporu üretir."""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Literal

import torch

from rcc.compator import compare_unit
from rcc.contracts.claims import PaperClaimSet
from rcc.contracts.common import RunMeta
from rcc.contracts.comparison import ComparisonReport, compute_report_id
from rcc.contracts.llm import LLMResponse
# Model adını ağır yerel model bağımlılıklarını yüklemeden sözleşmeden al.
from rcc.contracts.local_embeddings import LocalEmbbed as LocalEmbeddingConfig
# Reranking sözleşmesi ağır model modülünü içe aktarmaz.
from rcc.contracts.local_reranker import LocalRerankerConfig, RerankFn
from rcc.contracts.paper import ParsedPaper
from rcc.contracts.project import ResearchProject
from rcc.evren_adapter import embed_texts
from rcc.llm_client import LLMClient
from rcc.retrieval import rank_claims
from rcc.text_utils import sha256_hex


_MAX_CANDIDATES = 5


# Sağlayıcı seçimini mevcut Evren ve yerel model seçenekleriyle sınırla.
EmbeddingProvider = Literal["evren", "local"]
# Aynı sözleşme test ve benchmark fonksiyonları için de geçerlidir.
EmbedderFn = Callable[[Sequence[str]], torch.Tensor]


def resolve_reranking_config(top_k: int, *, injected: bool = False) -> dict[str, Any]:
    """CLI ve pipeline için hash'e girecek ortak reranking kaydını verir."""
    if type(top_k) is not int or top_k < 0:
        raise ValueError("rerank_top_k negatif olmayan bir tam sayı olmalıdır.")
    return {
        "enabled": top_k > 0, "rerank_top_k": top_k,
        "model": LocalRerankerConfig().model_name if top_k > 0 and not injected else None,
        "source": "injected" if injected else "local",
    }


def resolve_embed_fn(provider: EmbeddingProvider = "evren") -> EmbedderFn:
    # Eski pipeline.embed_texts referansını ve mevcut test uyumunu koru.
    if provider == "evren":
        return embed_texts
    if provider == "local":
        # Yerel bağımlılıkları yalnızca bu sağlayıcı seçildiğinde içe aktar.
        from rcc.local_embeddings import embed_texts as local_embed_texts

        return local_embed_texts
    # Geçersiz seçimde embedding veya ağ çağrısı yapmadan dur.
    raise ValueError(f"Desteklenmeyen embedding sağlayıcısı: {provider!r}")


def resolve_embed_fns(provider: EmbeddingProvider = "evren") -> tuple[EmbedderFn, EmbedderFn]:
    """Sırasıyla (passage_embed_fn, query_embed_fn) döndürür."""
    # Evren'in eski fonksiyon referansını ve test enjeksiyonunu koru.
    if provider == "evren":
        embed = resolve_embed_fn(provider)
        return embed, embed
    if provider == "local":
        # Yerel claim ve sorgular kendi E5 önekleriyle işlenir.
        from rcc.local_embeddings import embed_passages, embed_queries

        return embed_passages, embed_queries
    raise ValueError(f"Desteklenmeyen embedding sağlayıcısı: {provider!r}")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def resolve_embedding_model(provider: EmbeddingProvider = "evren") -> str:
    # Config kaydı ve doğrulama aynı sağlayıcının model adını kullansın.
    if provider == "evren":
        return "qwen3-embedding-8b"
    if provider == "local":
        return LocalEmbeddingConfig().model_name
    raise ValueError(f"Desteklenmeyen embedding sağlayıcısı: {provider!r}")


def validate_retrieval_config(
    retrieval: Any, *, embedding_provider: EmbeddingProvider = "evren",
) -> None:
    # Varsayılan Evren davranışını koruyarak modele tam eşleşme uygula.
    expected = {
        "method": "dense", "embedding_model": resolve_embedding_model(embedding_provider),
        "top_k": _MAX_CANDIDATES,
    }
    if _canonical_json(retrieval) != _canonical_json(expected):
        raise ValueError("Retrieval ayarları yapılandırma kaydıyla uyuşmuyor.")


def _verified_config_hash(
    config: Mapping[str, Any] | None, saved_hash: str, model: str, settings: Mapping[str, Any],
    taxonomy_version: str, *, embedding_provider: EmbeddingProvider = "evren",
) -> str:
    if config is None:
        raise ValueError("config_hash doğrulaması için çıkarımda kullanılan tam yapılandırma kaydı gerekli.")
    digest = sha256_hex(_canonical_json(dict(config)))
    if digest != saved_hash:
        raise ValueError("Tam yapılandırma kaydının config_hash değeri çıkarım kaydıyla uyuşmuyor.")
    comparison = config.get("comparison")
    if not isinstance(comparison, Mapping) or comparison.get("model") != model:
        raise ValueError("Karşılaştırma modeli yapılandırma kaydıyla uyuşmuyor.")
    if _canonical_json(comparison.get("settings")) != _canonical_json(dict(settings)):
        raise ValueError("Karşılaştırma settings değeri yapılandırma kaydıyla uyuşmuyor.")
    # Hash'e giren kaydı değiştirmeden seçilen sağlayıcıyla doğrula.
    validate_retrieval_config(config.get("retrieval"), embedding_provider=embedding_provider)
    if config.get("taxonomy_version") != taxonomy_version:
        raise ValueError("taxonomy_version yapılandırma kaydıyla uyuşmuyor.")
    return digest


def _table_header(text: str, quote: str, start: int | None) -> str | None:
    """Olası tüm alıntı konumları aynı işaretli Markdown başlığını veriyorsa onu döndürür."""
    lines = text.split("\n")

    def header_at(offset: int) -> str | None:
        row = text.count("\n", 0, offset)
        if not lines[row].lstrip().startswith("|"):
            return None
        first = row
        while first > 0 and lines[first - 1].lstrip().startswith("|"):
            first -= 1
        if first + 2 <= row and re.fullmatch(r"\|(?:[ \t]*:?-+:?[ \t]*\|)+", lines[first + 1].strip()):
            return lines[first]
        return None

    if start is not None:
        return header_at(start)
    pos = text.index(quote)
    header = header_at(pos)
    while header is not None:
        pos = text.find(quote, pos + 1)
        if pos < 0:
            break
        if header_at(pos) != header:
            return None
    return header


def _validated_source_context(
    project: ResearchProject,
    paper: ParsedPaper,
    claim_set: PaperClaimSet,
) -> dict[str, str]:
    if paper.paper_id != claim_set.paper_id:
        raise ValueError(
            f"Makale kimliği uyuşmuyor: paper={paper.paper_id}, claim_set={claim_set.paper_id}"
        )
    if not project.units:
        raise ValueError("Proje birim listesi boş olamaz.")
    for unit in project.units:
        if unit.type not in {"hypothesis", "contribution_claim"}:
            raise ValueError(f"Desteklenmeyen birim türü: {unit.id} ({unit.type})")
    if not claim_set.claims:
        raise ValueError("Claim kümesi boş olamaz.")

    blocks = {block.block_id: block for block in paper.blocks}
    block_order = {block_id: i for i, block_id in enumerate(blocks)}
    context = {}
    for claim in claim_set.claims:
        excerpts: dict[str, list[str]] = {}
        for evidence in claim.evidence:
            location = f"claim={claim.id}, block={evidence.block_id}"
            if not evidence.quote_verified or evidence.match_type != "exact":
                raise ValueError(f"Yalnızca doğrulanmış exact kanıt kabul edilir: {location}")
            block = blocks.get(evidence.block_id)
            if block is None:
                raise ValueError(f"Kanıt bloğu makalede bulunamadı: {location}")
            if evidence.page != block.page:
                raise ValueError(f"Kanıt sayfası kaynak blokla uyuşmuyor: {location}")

            start, end = evidence.quote_start, evidence.quote_end
            if start is None and end is None:
                if evidence.quote not in block.text:
                    raise ValueError(f"Ofsetsiz exact alıntı kaynak blokta bulunamadı: {location}")
            else:
                if start is None or end is None or not 0 <= start < end <= len(block.text):
                    raise ValueError(f"Kanıt ofsetleri blok sınırları dışında: {location}")
                if block.text[start:end] != evidence.quote:
                    raise ValueError(f"Kanıt alıntısı belirtilen kaynak aralığıyla uyuşmuyor: {location}")
            parts = excerpts.setdefault(block.block_id, [])
            if block.kind == "table":
                header = _table_header(block.text, evidence.quote, start)
                if header is not None and header not in parts:
                    parts.append(header)
            parts.append(evidence.quote)
        sections = []
        for block_id in sorted(excerpts, key=block_order.__getitem__):
            block = blocks[block_id]
            sections.append("\n".join([
                f"[{block_id}; page={block.page}; kind={block.kind}]", *excerpts[block_id],
            ]))
        context[claim.id] = "\n\n".join(sections)
    return context


def run_comparison_pipeline(
    project: ResearchProject,
    paper: ParsedPaper,
    claim_set: PaperClaimSet,
    *,
    client: LLMClient,
    model: str,
    settings: Mapping[str, Any],
    taxonomy_version: str | None = None,
    config_record: Mapping[str, Any] | None = None,
    was_cache_hit: Callable[[], bool] | None = None,
    # Yeni seçenekler yalnızca adla verilir; eski çağrılar Evren kullanır.
    embedding_provider: EmbeddingProvider = "evren",
    embed_fn: EmbedderFn | None = None,
    # Sıfır varsayılanı mevcut akışın kaydını ve bağımlılıklarını korur.
    rerank_top_k: int = 0,
    rerank_fn: RerankFn | None = None,
) -> ComparisonReport:
    """İlk hatayı çağırana iletir ve kısmi rapor üretmez. not_addressed ile devam eder.

    config_record, çıkarım hash'inin üretildiği tam JSON nesnesidir. comparison
    altında model ve settings, retrieval altında method, embedding_model ve top_k
    (aday üst sınırı), kökte taxonomy_version beklenir. Tüm kayıt hash'e girer.
    Taksonomi sürümü çıkarım kaydında yoksa taxonomy_version ile verilir.
    was_cache_hit son generate çağrısının cache sonucunu bildirir. Önbelleksiz
    bir istemci için çağıran lambda: False verebilir. Tokenlar yanıt sayaçlarının
    toplamıdır. Süre ortak embedding'den son birim sonucuna kadar ölçülür.
    embedding_provider varsayılan olarak Evren kullanır; embed_fn verilirse
    sağlayıcı seçimi yerine doğrudan bu fonksiyon çağrılır.
    rerank_top_k > 0 ise config_record.reranking, resolve_reranking_config
    çıktısıyla eşleşmelidir; bu kayıt çıkarım aşamasından önce hash'e katılır.
    Özel rerank_fn için injected=True kullanılır; model adı varsayılmaz.
    """
    # Geçersiz K, kaynak doğrulaması ve bütün dış çağrılardan önce reddedilir.
    if type(rerank_top_k) is not int or rerank_top_k < 0:
        raise ValueError("rerank_top_k negatif olmayan bir tam sayı olmalıdır.")
    context = _validated_source_context(project, paper, claim_set)
    extraction = claim_set.run_meta
    if extraction.pipeline_config not in {None, "C"}:
        raise ValueError("Claim kümesinin pipeline_config değeri retrieval konfigürasyonu C ile uyuşmuyor.")
    if taxonomy_version is None:
        taxonomy_version = extraction.taxonomy_version
    if not taxonomy_version or not taxonomy_version.strip():
        raise ValueError("Rapor için taxonomy_version gerekli.")
    if extraction.taxonomy_version is not None and extraction.taxonomy_version != taxonomy_version:
        raise ValueError("taxonomy_version, claim kümesindeki taksonomi sürümüyle uyuşmuyor.")
    if not model.strip():
        raise ValueError("Karşılaştırma modeli boş olamaz.")

    settings = json.loads(_canonical_json(dict(settings)))
    # Sağlayıcı uyumsuzluğunu embedding ve LLM çağrılarından önce reddet.
    config_hash = _verified_config_hash(
        config_record, extraction.config_hash, model, settings, taxonomy_version,
        embedding_provider=embedding_provider,
    )
    if was_cache_hit is None:
        raise ValueError("RunMeta.cache_hits için istemcinin cache hit bilgisi gerekli.")
    if rerank_top_k > 0:
        # Kayıtlı çalışma kimliği, kullanılan reranking ayarlarını da kapsasın.
        expected = resolve_reranking_config(rerank_top_k, injected=rerank_fn is not None)
        if _canonical_json(config_record.get("reranking")) != _canonical_json(expected):
            raise ValueError("Reranking ayarları yapılandırma kaydıyla uyuşmuyor.")
        if rerank_fn is None:
            # Ortak üretim fonksiyonu yalnızca reranking açıkken yüklenir.
            from rcc.local_reranker import rerank_candidates

            rerank_fn = rerank_candidates
    # Açıkça verilen fonksiyon önceliklidir; aksi halde sağlayıcıyı bir kez çöz.
    # Özel enjeksiyonda tek fonksiyonu iki rol için de kullan.
    if embed_fn is not None:
        passage_embed_fn = query_embed_fn = embed_fn
    else:
        passage_embed_fn, query_embed_fn = resolve_embed_fns(embedding_provider)
    llm_calls = cache_hits = input_tokens = output_tokens = 0

    def generate(
        messages: Sequence[Mapping[str, Any]], *, model: str, settings: Mapping[str, Any]
    ) -> LLMResponse:
        nonlocal llm_calls, cache_hits, input_tokens, output_tokens
        response = client.generate(messages, model=model, settings=settings)
        if response.input_tokens is None or response.output_tokens is None:
            raise ValueError("RunMeta için karşılaştırma yanıtında giriş ve çıkış token sayıları gerekli.")
        if response.input_tokens < 0 or response.output_tokens < 0:
            raise ValueError("Karşılaştırma yanıtındaki token sayıları negatif olamaz.")
        hit = was_cache_hit()
        if type(hit) is not bool:
            raise ValueError("RunMeta.cache_hits için her çağrının cache hit durumu bilinmeli.")
        llm_calls += 1
        cache_hits += int(hit)
        input_tokens += response.input_tokens
        output_tokens += response.output_tokens
        return response

    measured_client = LLMClient(generate)
    started_at = datetime.now(timezone.utc)
    started = perf_counter()
    by_id = {claim.id: claim for claim in claim_set.claims}
    claim_ids = list(by_id)
    # Aynı ham claim metinleri ortak reranker sözleşmesine verilir.
    claim_texts_by_id = {cid: claim.text for cid, claim in by_id.items()} if rerank_top_k > 0 else None
    top_k = min(_MAX_CANDIDATES, len(claim_ids))
    # Reranker havuzu genişleyebilir; comparator sınırı ve kayıtlı top_k değişmez.
    retrieval_top_k = min(max(top_k, rerank_top_k), len(claim_ids))
    # Claim ve sorguların tamamı aynı embedding sağlayıcısını kullansın.
    claim_embeddings = passage_embed_fn([claim.text for claim in by_id.values()])
    results = []
    for unit in project.units:
        query_embedding = query_embed_fn([unit.text])
        matches = rank_claims(query_embedding, claim_embeddings, claim_ids, top_k=retrieval_top_k)
        if rerank_top_k > 0:
            # İlk aşamanın aday listesi ortak fonksiyondan sonra karşılaştırılır.
            matches = rerank_fn(unit.text, matches, claim_texts_by_id, top_k=rerank_top_k)
            # Geniş havuzdan yeniden sıralanan yalnızca ilk beş aday karşılaştırılır.
            matches = matches[:top_k]
        candidates = [by_id[claim_id] for claim_id, _ in matches]
        result = compare_unit(
            unit, candidates, measured_client, model=model, settings=settings,
            source_context={claim.id: context[claim.id] for claim in candidates},
        )
        results.append(result)

    comparison = RunMeta(
        stage="comparison", model=model, taxonomy_version=taxonomy_version,
        config_hash=config_hash, pipeline_config="C",
        llm_calls=llm_calls, cache_hits=cache_hits, input_tokens=input_tokens, output_tokens=output_tokens,
        latency_ms=int((perf_counter() - started) * 1000), started_at=started_at,
    )
    return ComparisonReport(
        schema_version=claim_set.schema_version,
        report_id=compute_report_id(project.project_id, project.version, paper.paper_id, config_hash),
        project_id=project.project_id, project_version=project.version, paper_id=paper.paper_id,
        taxonomy_version=taxonomy_version, results=results, paper_coverage=claim_set.coverage,
        stage_meta=[extraction, comparison], created_at=datetime.now(timezone.utc),
    )
