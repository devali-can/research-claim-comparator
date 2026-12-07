"""Doğrulanmış makale bloklarından claim kümesi ve çıkarım kapsamını üretir."""

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from time import perf_counter
from typing import Any
from urllib.error import HTTPError

from rcc.claim_extractor import (
    SCHEMA_REPAIR_POLICY, ClaimOutputError, _clean_json_text, build_claim_messages, extract_block_claims,
)
from rcc.contracts.claims import ExtractionCoverage, PaperClaimSet, SkippedSection
from rcc.contracts.common import RunMeta, SectionRole
from rcc.contracts.llm import ClaimExtractorOutput, LLMResponse
from rcc.contracts.paper import PaperBlock, ParsedPaper
from rcc.llm_client import LLMClient
from rcc.text_utils import sha256_hex


_LOGGER = logging.getLogger(__name__)


def section_role(block: PaperBlock) -> SectionRole:
    """Tam makale betiğinin bölüm, sayfa ve blok kurallarını uygular."""
    section = " / ".join(block.section_path).casefold()
    result_blocks = {"p5-b6", "p5-b7", "p5-b8", "p5-b9", "p6-b1", "p6-b2",
                     "p6-b7", "p6-b11", "p7-b1", "p7-b2", "p7-b3", "p7-b4", "p7-b5", "p7-b6"}
    if block.page in (11, 12) or "appendix a:" in section:
        return "method"
    if "appendix b:" in section:
        return "other"
    if "limitations" in section:
        return "discussion"
    if any(item.casefold() == "abstract" for item in block.section_path):
        return "abstract"
    if section.startswith("1 introduction"):
        return "introduction"
    if block.block_id in result_blocks or "3.2 descriptive statistics" in section:
        return "results"
    if section.startswith(("2 rag", "3 a benchmarking dataset")):
        return "method"
    if section.startswith("4 benchmarking"):
        return "discussion" if "4.3 other use cases" in section else "method"
    if section.startswith("5 related work"):
        return "other"
    return "conclusion" if section.startswith("6 conclusion") else "other"


def run_paper_claim_pipeline(
    paper: ParsedPaper,
    *,
    client: LLMClient,
    config_record: Mapping[str, Any],
    was_cache_hit: Callable[[], bool],
) -> PaperClaimSet:
    """Çağıranın onayladığı tam config_record içindeki extraction.model ve settings'i kullanır.

    was_cache_hit son generate çağrısının cache durumunu verir. Önbelleksiz
    istemci için lambda: False kullanılır. Token toplamı bu koşudaki yeni
    çağrılara aittir. İlk blok hatası kısmi küme döndürmeden çağırana iletilir.
    extraction.schema_repair, once-v1 ise bir şema düzeltmesine izin verir.
    """
    canonical = json.dumps(dict(config_record), sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False)
    config = json.loads(canonical)
    extraction = config.get("extraction")
    if not isinstance(extraction, dict):
        raise ValueError("Tam çalışma yapılandırmasında extraction kaydı gerekli.")
    model = extraction.get("model")
    settings = extraction.get("settings")
    if not isinstance(model, str) or not model.strip() or not isinstance(settings, dict):
        raise ValueError("extraction.model ve extraction.settings gerekli.")
    repair_policy = extraction.get("schema_repair")
    if repair_policy not in (None, SCHEMA_REPAIR_POLICY):
        raise ValueError(f"extraction.schema_repair değeri {SCHEMA_REPAIR_POLICY} olmalı.")
    if "prompt_schema_sha256" in extraction:
        system_prompt = build_claim_messages(paper.blocks[0])[0]["content"]
        if sha256_hex(system_prompt) != extraction["prompt_schema_sha256"]:
            raise ValueError("extraction.prompt_schema_sha256 mevcut çıkarım promptu ve şemasıyla uyuşmuyor.")

    started_at = datetime.now(timezone.utc)
    started = perf_counter()
    claims = []
    processed_sections = {}
    skipped_sections = {}
    blocks_considered = candidates = calls = hits = input_tokens = output_tokens = 0
    responses: list[LLMResponse] = []

    def generate(
        messages: Sequence[Mapping[str, Any]], *, model: str, settings: Mapping[str, Any]
    ) -> LLMResponse:
        nonlocal calls, hits, input_tokens, output_tokens
        attempt = "correction" if responses else "initial"
        _LOGGER.info("block=%s attempt=%s started", block.block_id, attempt)
        response = client.generate(messages, model=model, settings=settings)
        hit = was_cache_hit()
        if type(hit) is not bool:
            raise ValueError("Cache hit bilgisi eksik.")
        _LOGGER.info(
            "block=%s attempt=%s cache_hit=%s input_tokens=%s output_tokens=%s",
            block.block_id, attempt, hit, response.input_tokens, response.output_tokens,
        )
        if not hit:
            if response.input_tokens is None or response.output_tokens is None:
                raise ValueError("Giriş veya çıkış token sayısı eksik.")
            if response.input_tokens < 0 or response.output_tokens < 0:
                raise ValueError("Token sayıları negatif olamaz.")
            input_tokens += response.input_tokens
            output_tokens += response.output_tokens
        calls += 1
        hits += int(hit)
        responses.append(response)
        return response

    measured_client = LLMClient(generate)
    for block in paper.blocks:
        section = " / ".join(block.section_path) or block.block_id
        if block.in_references:
            skipped_sections[section] = None
            continue
        responses.clear()
        try:
            accepted = extract_block_claims(
                block, measured_client, model=model, settings=settings, section_role=section_role(block),
                start_claim_number=len(claims) + 1,
                repair_schema_errors=repair_policy == SCHEMA_REPAIR_POLICY,
            )
            output = ClaimExtractorOutput.model_validate_json(_clean_json_text(responses[-1].text))
        except ClaimOutputError:
            raise
        except Exception as exc:
            detail = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
            raise RuntimeError(f"{block.block_id} bloğunda çıkarım başarısız ({detail}).") from exc
        candidates += len(output.claims)
        claims.extend(accepted)
        processed_sections[section] = None
        blocks_considered += 1

    return PaperClaimSet(
        schema_version=paper.schema_version, paper_id=paper.paper_id, claims=claims,
        coverage=ExtractionCoverage(
            sections_processed=list(processed_sections),
            sections_skipped=[SkippedSection(section=name, reason="in_references") for name in skipped_sections],
            blocks_total=len(paper.blocks), blocks_considered=blocks_considered,
            claims_extracted=len(claims), claims_dropped_unverified=candidates - len(claims),
        ),
        run_meta=RunMeta(
            stage="claim_extraction", model=model, config_hash=sha256_hex(canonical),
            taxonomy_version=config.get("taxonomy_version"), pipeline_config=config.get("pipeline_config"),
            llm_calls=calls, cache_hits=hits, input_tokens=input_tokens, output_tokens=output_tokens,
            started_at=started_at, latency_ms=int((perf_counter() - started) * 1000),
        ),
    )
