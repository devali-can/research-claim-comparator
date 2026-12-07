import json
from hashlib import sha256
from unittest.mock import Mock

import pytest
from rcc.claim_extractor import SCHEMA_REPAIR_POLICY, ClaimOutputError, build_claim_messages
from rcc.contracts.claims import PaperClaimSet
from rcc.contracts.llm import LLMResponse
from rcc.contracts.paper import PaperBlock, ParsedPaper
from rcc.llm_client import LLMClient
from rcc.paper_claim_pipeline import run_paper_claim_pipeline


def block(block_id, section, text, *, reference=False):
    page = int(block_id.split("-")[0][1:])
    return PaperBlock(block_id=block_id, page=page, section_path=section, kind="paragraph",
                     text=text, in_references=reference, boxes=[])


@pytest.fixture
def paper():
    return ParsedPaper(
        schema_version="0.1", paper_id="a" * 64, language="tr", page_count=7,
        parser="test", warnings=[], blocks=[
            block("p1-b1", ["Abstract"], "Özet."),
            block("p2-b1", ["Kaynakça"], "Kaynak A.", reference=True),
            block("p3-b1", ["2 RAG"], "Yöntem cümlesi."),
            block("p4-b1", ["2 RAG"], "Birinci seçim. İkinci seçim."),
            block("p5-b6", ["Deney", "Ölçüm"], "Sonuç."),
            block("p7-b1", ["Kaynakça"], "Kaynak B.", reference=True),
        ],
    )


@pytest.fixture
def config(paper):
    prompt = build_claim_messages(paper.blocks[0])[0]["content"]
    return {
        "extraction": {
            "model": "sahte-model", "settings": {"thinking": False},
            "prompt_schema_sha256": sha256(prompt.encode()).hexdigest(),
        },
        "taxonomy_version": "örnek", "comparison": {"model": "başka-model", "settings": {}},
        "retrieval": {"method": "dense", "embedding_model": "qwen3-embedding-8b", "top_k": 5},
    }


def candidate(quote):
    return dict(exact_quote=quote, claim=quote, type="finding", attribution="own_result", certainty="asserted")


def response(*quotes, input_tokens=5, output_tokens=3, fenced=False):
    text = json.dumps({"claims": [candidate(q) for q in quotes]}, ensure_ascii=False)
    if fenced:
        text = f"```json\n{text}\n```"
    return LLMResponse(text=text, input_tokens=input_tokens, output_tokens=output_tokens)


def test_counts_ids_roles_and_usage_come_from_observed_blocks(paper, config):
    generate = Mock(side_effect=[
        response(fenced=True),
        response("Kaynakta yok.", input_tokens=80, output_tokens=70),
        response("Başka alıntı.", "Birinci seçim.", "İkinci seçim.", fenced=True),
        response("Sonuç.", "Uydurma."),
    ])
    result = run_paper_claim_pipeline(
        paper, client=LLMClient(generate), config_record=config,
        was_cache_hit=Mock(side_effect=[False, True, False, False]),
    )
    sent = [json.loads(c.args[0][1]["content"])["text"] for c in generate.call_args_list]
    assert sent == [b.text for b in paper.blocks if not b.in_references]
    assert all(c.kwargs == {"model": "sahte-model", "settings": {"thinking": False}}
               for c in generate.call_args_list)
    assert [(c.id, c.text, c.section_role, c.evidence[0].block_id) for c in result.claims] == [
        ("PC01", "Birinci seçim.", "method", "p4-b1"),
        ("PC02", "İkinci seçim.", "method", "p4-b1"),
        ("PC03", "Sonuç.", "results", "p5-b6"),
    ]
    assert result.coverage.model_dump() == {
        "sections_processed": ["Abstract", "2 RAG", "Deney / Ölçüm"],
        "sections_skipped": [{"section": "Kaynakça", "reason": "in_references"}],
        "blocks_total": 6, "blocks_considered": 4, "claims_extracted": 3, "claims_dropped_unverified": 3,
    }
    meta = result.run_meta
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert meta.config_hash == sha256(canonical.encode("utf-8")).hexdigest()
    assert meta.taxonomy_version == "örnek"
    assert (meta.llm_calls, meta.cache_hits, meta.input_tokens, meta.output_tokens) == (4, 1, 15, 9)
    assert result.paper_id == paper.paper_id and meta.stage == "claim_extraction"
    assert PaperClaimSet.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(("failure", "cause_type"), [
    (TimeoutError("timeout"), TimeoutError),
    (response(input_tokens=None), ValueError),
    (response(output_tokens=None), ValueError),
])
def test_first_failure_includes_block_id_and_stops(paper, config, failure, cause_type):
    generate = Mock(side_effect=[response("Özet."), failure])
    with pytest.raises(RuntimeError, match="p3-b1") as caught:
        run_paper_claim_pipeline(paper, client=LLMClient(generate), config_record=config, was_cache_hit=lambda: False)
    assert isinstance(caught.value.__cause__, cause_type)
    assert generate.call_count == 2


def test_unknown_cache_status_fails_on_first_block(paper, config):
    generate = Mock(return_value=response())
    with pytest.raises(RuntimeError, match="p1-b1") as caught:
        run_paper_claim_pipeline(paper, client=LLMClient(generate), config_record=config, was_cache_hit=lambda: None)
    assert "Cache hit" in str(caught.value.__cause__)
    generate.assert_called_once()


@pytest.mark.parametrize("change", ["no_extraction", "no_settings", "different_prompt"])
def test_incomplete_or_inapplicable_configuration_prevents_calls(paper, config, change):
    if change == "no_extraction":
        del config["extraction"]
    elif change == "no_settings":
        del config["extraction"]["settings"]
    else:
        config["extraction"]["prompt_schema_sha256"] = "0" * 64
    generate = Mock()
    with pytest.raises(ValueError):
        run_paper_claim_pipeline(paper, client=LLMClient(generate), config_record=config, was_cache_hit=lambda: False)
    generate.assert_not_called()


def test_only_references_produces_known_zero_counts(paper, config):
    references = ParsedPaper.model_validate({
        **paper.model_dump(), "blocks": [b for b in paper.blocks if b.in_references],
    })
    generate = Mock()
    hit = Mock()
    result = run_paper_claim_pipeline(references, client=LLMClient(generate), config_record=config, was_cache_hit=hit)
    generate.assert_not_called()
    hit.assert_not_called()
    assert result.claims == [] and result.coverage.sections_processed == []
    assert (result.coverage.blocks_total, result.coverage.blocks_considered) == (2, 0)
    assert result.coverage.claims_dropped_unverified == result.run_meta.llm_calls == result.run_meta.input_tokens == 0


def test_one_correction_counts_both_calls_but_only_final_candidates(paper, config, caplog):
    config["extraction"]["schema_repair"] = SCHEMA_REPAIR_POLICY
    bad = LLMResponse(
        text=json.dumps({"claims": [candidate("Özet."), {**candidate("Özet."), "type": "definition"}]}),
        input_tokens=10, output_tokens=7,
    )
    generate = Mock(side_effect=[bad, response("Özet.", "Kaynakta yok."), response(), response(), response()])
    with caplog.at_level("INFO", logger="rcc.paper_claim_pipeline"):
        result = run_paper_claim_pipeline(
            paper, client=LLMClient(generate), config_record=config,
            was_cache_hit=Mock(side_effect=[True, False, False, False, False]),
        )
    assert generate.call_count == 5
    assert "claims.1.type (literal_error)" in generate.call_args_list[1].args[0][-1]["content"]
    assert [c.id for c in result.claims] == ["PC01"]
    assert result.coverage.claims_dropped_unverified == 1
    meta = result.run_meta
    assert (meta.llm_calls, meta.cache_hits, meta.input_tokens, meta.output_tokens) == (5, 1, 20, 12)
    assert "block=p1-b1 attempt=initial cache_hit=True input_tokens=10 output_tokens=7" in caplog.text
    assert "block=p1-b1 attempt=correction cache_hit=False input_tokens=5 output_tokens=3" in caplog.text


@pytest.mark.parametrize("failure", [LLMResponse(text="{", input_tokens=3, output_tokens=2), TimeoutError()])
def test_failed_correction_stops_on_same_block(paper, config, failure):
    config["extraction"]["schema_repair"] = SCHEMA_REPAIR_POLICY
    generate = Mock(side_effect=[LLMResponse(text="{", input_tokens=3, output_tokens=2), failure])
    expected = RuntimeError if isinstance(failure, TimeoutError) else ClaimOutputError
    with pytest.raises(expected, match="p1-b1"):
        run_paper_claim_pipeline(paper, client=LLMClient(generate), config_record=config, was_cache_hit=lambda: False)
    assert generate.call_count == 2
    assert generate.call_args_list[0].args[0][1] == generate.call_args_list[1].args[0][1]


def test_legacy_config_does_not_request_correction(paper, config):
    generate = Mock(return_value=LLMResponse(text="{", input_tokens=3, output_tokens=2))
    with pytest.raises(ClaimOutputError, match="p1-b1"):
        run_paper_claim_pipeline(paper, client=LLMClient(generate), config_record=config, was_cache_hit=lambda: False)
    generate.assert_called_once()
