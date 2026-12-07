import json
import builtins
import sys
from datetime import datetime, timezone
from hashlib import sha256
from unittest.mock import Mock, call
from types import SimpleNamespace

import pytest
import torch

from rcc import compator, evren_adapter, pipeline, retrieval
from rcc.contracts.claims import ExtractionCoverage, PaperClaim, PaperClaimSet
from rcc.contracts.common import RunMeta
from rcc.contracts.comparison import ComparisonReport, compute_report_id
from rcc.contracts.evidence import Evidence
from rcc.contracts.llm import LLMResponse
from rcc.contracts.paper import PaperBlock, ParsedPaper
from rcc.contracts.project import ProjectUnit, ResearchProject
from rcc.llm_client import LLMClient


BLOCK_TEXT = "Ön bilgi.\nTürkçe kanıt.\nSon."
QUOTE = "Türkçe kanıt."
START = BLOCK_TEXT.index(QUOTE)
END = START + len(QUOTE)


def config_record(*, model="offline-fixture", settings=None, taxonomy_version="test-v1"):
    return {
        "comparison": {"model": model, "settings": {"temperature": 0} if settings is None else settings},
        "retrieval": {"method": "dense", "top_k": 5, "embedding_model": "qwen3-embedding-8b"},
        "taxonomy_version": taxonomy_version,
        "extraction": {"model": None, "source": "çevrimdışı örnek"},
    }


@pytest.fixture(autouse=True)
def forbid_execution(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("Beklenmeyen çağrı"))
    for name in ("embed_texts", "rank_claims", "compare_unit"):
        monkeypatch.setattr(pipeline, name, forbidden)
    monkeypatch.setattr(evren_adapter, "urlopen", forbidden)
    yield forbidden
    forbidden.assert_not_called()


@pytest.fixture
def records():
    def make(*, evidence_updates=None, project_updates=None, claim_paper_id="a" * 64,
             empty_claims=False, taxonomy_version="test-v1", pipeline_config=None, config=None):
        now = datetime(2026, 12, 6, tzinfo=timezone.utc)
        unit = ProjectUnit(id="H01", type="hypothesis", text="Hipotez.", origin="inferred")
        project_fields = dict(
            schema_version="0.1", project_id="pipeline-example", version=1, language="tr",
            source_text=unit.text, raw_text_hash=sha256(unit.text.encode()).hexdigest(),
            units=[unit], status="draft", created_at=now,
        )
        project_fields.update(project_updates or {})
        project = ResearchProject(**project_fields)
        paper = ParsedPaper(
            schema_version="0.1", paper_id="a" * 64, language="tr", page_count=1,
            blocks=[PaperBlock(
                block_id="p1-b1", page=1, section_path=["Results"], kind="paragraph",
                text=BLOCK_TEXT, in_references=False, boxes=[],
            )], parser="offline-fixture", warnings=[],
        )
        evidence_fields = dict(
            block_id="p1-b1", page=1, section_path=["Results"], quote=QUOTE,
            quote_verified=True, match_type="exact", match_score=1.0,
            quote_start=START, quote_end=END,
        )
        evidence_fields.update(evidence_updates or {})
        claims = [] if empty_claims else [PaperClaim(
            id="PC01", type="finding", text="Örnek bulgu.", evidence=[Evidence(**evidence_fields)],
            attribution="own_result", cited_refs=[], certainty="asserted", section_role="results",
        )]
        if config is None:
            config = config_record()
        canonical = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        claim_set = PaperClaimSet(
            schema_version="0.1", paper_id=claim_paper_id, claims=claims,
            coverage=ExtractionCoverage(
                sections_processed=["Results"], sections_skipped=[], blocks_total=1,
                blocks_considered=1, claims_extracted=len(claims), claims_dropped_unverified=0,
            ),
            run_meta=RunMeta(
                stage="claim_extraction", model=None, config_hash=sha256(canonical.encode()).hexdigest(), llm_calls=0,
                taxonomy_version=taxonomy_version, pipeline_config=pipeline_config,
                cache_hits=0, input_tokens=0, output_tokens=0, latency_ms=0, started_at=now,
            ),
        )
        return project, paper, claim_set
    return make


def invoke(inputs, *, generate=None, **kwargs):
    if generate is None:
        generate = Mock(side_effect=AssertionError("Girdi doğrulanmadan model çağrıldı"))
    kwargs.setdefault("model", "offline-fixture")
    kwargs.setdefault("settings", {"temperature": 0})
    kwargs.setdefault("was_cache_hit", lambda: False)
    kwargs.setdefault("config_record", config_record())
    return pipeline.run_comparison_pipeline(*inputs, client=LLMClient(generate), **kwargs)


def response(unit, relation, ids, *, input_tokens=11, output_tokens=7):
    return LLMResponse(text=json.dumps({
        "unit_id": unit.id, "relation": relation, "rationale": "Test gerekçesi.",
        "setting_match": "unclear", "supporting_claim_ids": ids,
    }), input_tokens=input_tokens, output_tokens=output_tokens)


@pytest.fixture
def offline(monkeypatch, forbid_execution):
    embed = Mock(side_effect=lambda texts: torch.ones(len(texts), 1))
    compare = Mock(wraps=compator.compare_unit)
    monkeypatch.setattr(pipeline, "embed_texts", embed)
    monkeypatch.setattr(pipeline, "rank_claims", retrieval.rank_claims)
    monkeypatch.setattr(pipeline, "compare_unit", compare)
    return embed, compare


def run_one(inputs, **kwargs):
    unit = inputs[0].units[0]
    relation = "supports" if unit.type == "hypothesis" else "anticipated"
    return invoke(inputs, generate=Mock(return_value=response(unit, relation, ["PC01"])), **kwargs)


@pytest.mark.parametrize("with_offsets", [False, True])
@pytest.mark.parametrize("status", ["draft", "approved"])
@pytest.mark.parametrize(("unit_id", "unit_type"), [("H01", "hypothesis"), ("C01", "contribution_claim")])
def test_valid_inputs_produce_report_without_mutation(records, offline, with_offsets, status, unit_id, unit_type):
    project_updates = {
        "units": [ProjectUnit(id=unit_id, type=unit_type, text="Hipotez.", origin="inferred")],
        "status": status,
        "approved_at": datetime(2026, 12, 6, tzinfo=timezone.utc) if status == "approved" else None,
    }
    inputs = records(
        evidence_updates={} if with_offsets else {"quote_start": None, "quote_end": None},
        project_updates=project_updates,
    )
    before = [value.model_dump() for value in inputs]
    report = run_one(inputs)
    assert report.results[0].unit_id == unit_id
    assert [value.model_dump() for value in inputs] == before


def test_different_paper_id_is_rejected(records):
    with pytest.raises(ValueError, match="Makale kimliği"):
        invoke(records(claim_paper_id="c" * 64))


@pytest.mark.parametrize(("updates", "message"), [
    ({"block_id": "p1-b9"}, "Kanıt bloğu"),
    ({"page": 2}, "Kanıt sayfası"),
    ({"quote_start": -1}, "ofsetleri"),
    ({"quote_end": len(BLOCK_TEXT) + 1}, "ofsetleri"),
    ({"quote_start": len(BLOCK_TEXT), "quote_end": len(BLOCK_TEXT) + 1}, "ofsetleri"),
    ({"quote_start": 0, "quote_end": len(QUOTE)}, "belirtilen kaynak aralığı"),
    ({"quote": "türkçe kanıt."}, "belirtilen kaynak aralığı"),
    ({"quote": "Türkçe  kanıt."}, "belirtilen kaynak aralığı"),
    ({"quote_start": None, "quote_end": None, "quote": "Blokta bulunmayan alıntı."}, "Ofsetsiz exact"),
    ({"match_type": "fuzzy", "match_score": 0.9}, "doğrulanmış exact"),
])
def test_invalid_evidence_is_rejected_with_claim_and_block_ids(records, updates, message):
    inputs = records(evidence_updates=updates)
    before = inputs[2].model_dump()
    with pytest.raises(ValueError, match=message) as caught:
        invoke(inputs)
    assert "PC01" in str(caught.value)
    assert updates.get("block_id", "p1-b1") in str(caught.value)
    assert inputs[2].model_dump() == before


@pytest.mark.parametrize(("unit_id", "unit_type"), [
    ("RQ01", "research_question"), ("M01", "method"), ("EV01", "evaluation"), ("SC01", "scope"),
])
def test_unsupported_units_are_rejected(records, unit_id, unit_type):
    inputs = records(project_updates={"units": [
        ProjectUnit(id=unit_id, type=unit_type, text="Desteklenmeyen birim.", origin="inferred"),
    ]})
    with pytest.raises(ValueError, match="Desteklenmeyen birim türü") as caught:
        invoke(inputs)
    assert unit_id in str(caught.value) and unit_type in str(caught.value)


def test_empty_claim_set_is_rejected(records):
    with pytest.raises(ValueError, match="Claim kümesi boş"):
        invoke(records(empty_claims=True))


def test_empty_unit_list_is_rejected(records):
    with pytest.raises(ValueError, match="birim listesi boş"):
        invoke(records(project_updates={"units": []}))


def test_first_error_is_not_replaced_by_a_later_error(records):
    inputs = records(evidence_updates={"page": 2, "quote": "Yanlış alıntı."})
    with pytest.raises(ValueError, match="Kanıt sayfası") as caught:
        invoke(inputs)
    assert "PC01" in str(caught.value) and "p1-b1" in str(caught.value)


@pytest.mark.parametrize("start", [0, BLOCK_TEXT.index("Son.")])
def test_offsets_at_block_boundaries_are_valid(records, offline, start):
    inputs = records(evidence_updates={"quote_start": start, "quote_end": len(BLOCK_TEXT), "quote": BLOCK_TEXT[start:]})
    assert run_one(inputs).results[0].evidence[0].quote == BLOCK_TEXT[start:]


def test_ranked_candidates_context_and_report(records, offline):
    units = [
        ProjectUnit(id="H19", type="hypothesis", text="İlk sorgu.", origin="inferred"),
        ProjectUnit(id="C07", type="contribution_claim", text="İkinci sorgu.", origin="inferred"),
    ]
    project, paper, claim_set = records(project_updates={"units": units})
    table = PaperBlock(
        block_id="p1-b2", page=1, section_path=["Results"], kind="table",
        text="Tablo 1.\n\n| Model | Hits@10 |\n|:---|---:|\n| B | 0.99 |\n| A | 0.75 |",
        in_references=False, boxes=[],
    )
    paper = ParsedPaper.model_validate({**paper.model_dump(), "blocks": [*paper.blocks, table]})
    table_row = Evidence(
        block_id=table.block_id, page=1, section_path=table.section_path, quote="| A | 0.75 |",
        quote_verified=True, match_type="exact", match_score=1,
    )
    ids = ["PC31", "PC20", "PC49", "PC17", "PC04", "PC60"]
    claims = []
    saved = claim_set.claims[0]
    for cid in ids:
        evidence = [table_row, *saved.evidence] if cid == "PC31" else saved.evidence
        claims.append(PaperClaim.model_validate({
            **saved.model_dump(), "id": cid, "text": f"{cid} bulgusu.", "evidence": evidence,
        }))
    claim_set = PaperClaimSet.model_validate({
        **claim_set.model_dump(), "claims": claims,
        "coverage": {**claim_set.coverage.model_dump(), "claims_extracted": len(claims),
                     "blocks_total": 2, "blocks_considered": 2},
    })
    embed, compare = offline
    embed.side_effect = [
        torch.eye(6), torch.tensor([[1., 2., 3., 4., 5., 6.]]),
        torch.tensor([[6., 5., 4., 3., 2., 1.]]),
    ]
    generate = Mock(side_effect=[
        response(units[0], "not_addressed", []),
        response(units[1], "anticipated", ["PC31"], input_tokens=25, output_tokens=4),
    ])

    report = invoke((project, paper, claim_set), generate=generate, was_cache_hit=Mock(side_effect=[False, True]))

    assert embed.call_args_list == [
        call([claim.text for claim in claims]), call([units[0].text]), call([units[1].text]),
    ]
    assert compare.call_count == 2
    for invocation, unit, expected in zip(compare.call_args_list, units, [claims[:0:-1], claims[:5]]):
        assert invocation.args[0] == unit
        assert [c.id for c in invocation.args[1]] == [c.id for c in expected]
        assert all(c is original for c, original in zip(invocation.args[1], expected))
        assert list(invocation.kwargs["source_context"]) == [c.id for c in expected]
    context = compare.call_args_list[1].kwargs["source_context"]["PC31"]
    header = "| Model | Hits@10 |"
    assert context.index(QUOTE) < context.index(header) < context.index(table_row.quote)
    first_prompt, second_prompt = [c.args[0][1]["content"] for c in generate.call_args_list]
    assert header not in first_prompt
    assert header in second_prompt and table_row.quote in second_prompt
    for prompt in [first_prompt, second_prompt]:
        assert "| B | 0.99 |" not in prompt and "Ön bilgi." not in prompt and "Son." not in prompt
    assert all(c.kwargs == {"model": "offline-fixture", "settings": {"temperature": 0}}
               for c in generate.call_args_list)

    assert ComparisonReport.model_validate_json(report.model_dump_json()) == report
    assert [(r.unit_id, r.relation) for r in report.results] == [
        ("H19", "not_addressed"), ("C07", "anticipated"),
    ]
    assert report.results[0].evidence == []
    assert [(e.claim_id, e.quote) for e in report.results[1].evidence] == [
        ("PC31", table_row.quote), ("PC31", QUOTE),
    ]
    extraction, comparison = report.stage_meta
    assert extraction == claim_set.run_meta
    assert report.report_id == compute_report_id(project.project_id, project.version, paper.paper_id, extraction.config_hash)
    assert report.paper_coverage == claim_set.coverage
    assert report.taxonomy_version == comparison.taxonomy_version == extraction.taxonomy_version
    assert comparison.stage == "comparison" and comparison.pipeline_config == "C"
    assert comparison.model == "offline-fixture" and comparison.llm_calls == 2 and comparison.cache_hits == 1
    assert (comparison.input_tokens, comparison.output_tokens) == (36, 11)
    assert comparison.started_at <= report.created_at


def test_failure_in_second_unit_stops_before_third(records, offline):
    units = [ProjectUnit(id=f"H{n}", type="hypothesis", text=f"Birim {n}.", origin="inferred")
             for n in (17, 18, 19)]
    inputs = records(project_updates={"units": units})
    embed, compare = offline
    generate = Mock(side_effect=[
        response(units[0], "supports", ["PC01"]),
        response(units[1], "supports", ["PC99"]),
    ])
    with pytest.raises(ValueError, match="outside the candidate set"):
        invoke(inputs, generate=generate)
    assert [c.args[0].id for c in compare.call_args_list] == ["H17", "H18"]
    assert embed.call_args_list == [call(["Örnek bulgu."]), call([units[0].text]), call([units[1].text])]
    assert generate.call_count == 2


@pytest.mark.parametrize(("input_count", "output_count"), [(None, 7), (11, None), (None, None)])
def test_missing_usage_is_reported(records, offline, input_count, output_count):
    inputs = records()
    generate = Mock(return_value=response(inputs[0].units[0], "supports", ["PC01"],
                                          input_tokens=input_count, output_tokens=output_count))
    with pytest.raises(ValueError, match="token sayıları gerekli"):
        invoke(inputs, generate=generate)
    generate.assert_called_once()


def test_taxonomy_version_can_come_from_caller(records, offline):
    config = config_record(taxonomy_version="provided-v2")
    report = run_one(records(taxonomy_version=None, config=config), taxonomy_version="provided-v2", config_record=config)
    assert report.taxonomy_version == report.stage_meta[-1].taxonomy_version == "provided-v2"
    assert report.stage_meta[0].taxonomy_version is None


@pytest.mark.parametrize(("saved", "provided"), [(None, None), ("saved-v1", "other-v2")])
def test_unresolved_taxonomy_fails_before_embedding(records, saved, provided):
    with pytest.raises(ValueError, match="taxonomy_version"):
        invoke(records(taxonomy_version=saved), taxonomy_version=provided)


def test_conflicting_pipeline_config_fails_before_embedding(records):
    with pytest.raises(ValueError, match="pipeline_config"):
        invoke(records(pipeline_config="B"))


def test_one_claim_uses_one_candidate_and_measures_elapsed_time(records, offline, monkeypatch):
    rank = Mock(wraps=retrieval.rank_claims)
    monkeypatch.setattr(pipeline, "rank_claims", rank)
    monkeypatch.setattr(pipeline, "perf_counter", Mock(side_effect=[10., 10.125]))
    report = run_one(records())
    rank.assert_called_once()
    assert rank.call_args.kwargs == {"top_k": 1}
    assert report.results[0].evidence[0].claim_id == "PC01"
    assert report.stage_meta[-1].latency_ms == 125


@pytest.mark.parametrize("runtime", [
    {"settings": {"temperature": 1}},
    {"settings": {"temperature": False}},
    {"model": "different-model"},
])
def test_runtime_change_rejected_under_saved_hash(records, runtime):
    with pytest.raises(ValueError, match="yapılandırma kaydıyla uyuşmuyor"):
        invoke(records(), **runtime)


def test_verified_settings_change_produces_different_report_id(records, offline):
    previous = run_one(records())
    settings = {"temperature": 1}
    config = config_record(settings=settings)
    current = run_one(records(config=config), config_record=config, settings=settings)
    assert current.report_id != previous.report_id


def test_record_required_and_entire_record_hashed(records):
    with pytest.raises(ValueError, match="tam yapılandırma kaydı gerekli"):
        invoke(records(), config_record=None)
    changed = config_record()
    changed["extraction"]["source"] = "başka"
    with pytest.raises(ValueError, match="config_hash değeri"):
        invoke(records(), config_record=changed)


@pytest.mark.parametrize("change", [{"method": "hybrid"}, {"embedding_model": "other"}, {"top_k": 10}])
def test_signed_but_inapplicable_retrieval_configuration_rejected(records, change):
    config = config_record()
    config["retrieval"].update(change)
    with pytest.raises(ValueError, match="Retrieval ayarları"):
        invoke(records(config=config), config_record=config)


def test_cache_measurement_source_required_before_embedding(records):
    with pytest.raises(ValueError, match="cache hit bilgisi gerekli"):
        invoke(records(), was_cache_hit=None)


def test_unknown_cache_result_is_not_counted_as_miss(records, offline):
    with pytest.raises(ValueError, match="cache hit durumu bilinmeli"):
        run_one(records(), was_cache_hit=lambda: None)


@pytest.mark.parametrize(("text", "start", "expected"), [
    ("| A | 10 |\n| B | 20 |", None, None),
    ("Açıklama\n| Model | Değer |\n|---|---|\n| B | 20 |", None, "| Model | Değer |"),
    ("| Model | Değer |\n|---|---|\n| B | 20 |\n| B | 20 |", None, "| Model | Değer |"),
    ("| İlki |\n|---|\n| B | 20 |\n\n| İkincisi |\n|---|\n| B | 20 |", None, None),
])
def test_header_requires_identifiable_source_table(text, start, expected):
    assert pipeline._table_header(text, "| B | 20 |", start) == expected


def test_offset_selects_header_from_correct_table():
    text = "| İlk |\n|---|\n| B |\n\n| İkinci |\n|---|\n| B |"
    assert pipeline._table_header(text, "| B |", text.rindex("| B |")) == "| İkinci |"


@pytest.mark.parametrize("injected", [False, True])
def test_disabled_reranking_preserves_config_and_never_imports_model(records, offline, monkeypatch, injected):
    # Kapalı yol, enjekte edilen fonksiyonu ve ağır modül importunu kullanmaz.
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name not in {"rcc.local_reranker", "transformers"}
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    rerank = Mock(side_effect=AssertionError("Kapalı reranker çağrıldı."))
    config = config_record()
    before = json.dumps(config, sort_keys=True)
    inputs = records(config=config)
    report = run_one(inputs, config_record=config, rerank_top_k=0, rerank_fn=rerank if injected else None)
    rerank.assert_not_called()
    assert json.dumps(config, sort_keys=True) == before
    assert "reranking" not in config
    assert report.stage_meta[0].config_hash == report.stage_meta[1].config_hash == inputs[2].run_meta.config_hash


@pytest.mark.parametrize("value", [-1, -99, True, 1.5])
def test_invalid_rerank_top_k_fails_before_any_work(records, monkeypatch, value):
    # K doğrulaması kaynak doğrulamasından bile önce çalışır.
    validate = Mock(side_effect=AssertionError("Kaynaklara erken erişildi."))
    monkeypatch.setattr(pipeline, "_validated_source_context", validate)
    rerank = Mock()
    with pytest.raises(ValueError, match="rerank_top_k"):
        invoke(records(), rerank_top_k=value, rerank_fn=rerank)
    validate.assert_not_called()
    rerank.assert_not_called()


def test_injected_reranking_order_reaches_comparison_and_report(records, offline, monkeypatch):
    # Sahte fonksiyonun sırası karşılaştırma adaylarına ve seçilen kanıta yansır.
    config = config_record()
    config["reranking"] = pipeline.resolve_reranking_config(2, injected=True)
    before = json.dumps(config, sort_keys=True)
    project, paper, claims = records(config=config)
    second = claims.claims[0].model_copy(update={"id": "PC02", "text": "İkinci bulgu."})
    claims = claims.model_copy(update={
        "claims": [*claims.claims, second],
        "coverage": claims.coverage.model_copy(update={"claims_extracted": 2}),
    })
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name != "rcc.local_reranker"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    rerank = Mock(side_effect=lambda query, matches, texts, *, top_k: list(reversed(matches)))
    report = invoke(
        (project, paper, claims), config_record=config, rerank_top_k=2, rerank_fn=rerank,
        generate=Mock(return_value=response(project.units[0], "supports", ["PC02"])),
    )
    rerank.assert_called_once_with(
        project.units[0].text, [("PC01", 1.0), ("PC02", 1.0)],
        {"PC01": claims.claims[0].text, "PC02": second.text}, top_k=2,
    )
    assert [claim.id for claim in offline[1].call_args.args[1]] == ["PC02", "PC01"]
    assert report.results[0].evidence[0].claim_id == "PC02"
    assert json.dumps(config, sort_keys=True) == before
    assert config["reranking"] == {"enabled": True, "rerank_top_k": 2, "model": None, "source": "injected"}
    assert report.stage_meta[0].config_hash == report.stage_meta[1].config_hash


def test_enabled_reranking_resolves_shared_function_lazily(records, offline, monkeypatch):
    # Gerçek model yerine modül sınırındaki ortak fonksiyon kullanılır.
    rerank = Mock(side_effect=lambda query, matches, texts, *, top_k: list(matches))
    monkeypatch.setitem(sys.modules, "rcc.local_reranker", SimpleNamespace(rerank_candidates=rerank))
    config = config_record()
    config["reranking"] = pipeline.resolve_reranking_config(3)
    report = run_one(records(config=config), config_record=config, rerank_top_k=3)
    assert report.results[0].evidence[0].claim_id == "PC01"
    assert config["reranking"]["model"] == "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    rerank.assert_called_once()
    assert rerank.call_args.kwargs == {"top_k": 3}


def test_reranking_config_mismatch_fails_before_embedding(records):
    # Kullanılan K değeri, çıkarımda hash'e giren ayarı değiştiremez.
    config = config_record()
    config["reranking"] = pipeline.resolve_reranking_config(2, injected=True)
    rerank = Mock()
    with pytest.raises(ValueError, match="Reranking ayarları"):
        invoke(records(config=config), config_record=config, rerank_top_k=3, rerank_fn=rerank)
    rerank.assert_not_called()


@pytest.fixture
def ten_claim_records(records):
    # Sıra kayması beş adaylık sınırın ötesinde de gözlenebilsin.
    def make(config):
        project, paper, claim_set = records(config=config)
        claims = [claim_set.claims[0].model_copy(update={
            "id": f"PC{i:02}", "text": f"{i}. bulgu.",
        }) for i in range(1, 11)]
        claim_set = claim_set.model_copy(update={
            "claims": claims,
            "coverage": claim_set.coverage.model_copy(update={"claims_extracted": len(claims)}),
        })
        return project, paper, claim_set
    return make


@pytest.mark.parametrize("rerank_top_k", [3, 8, 25])
def test_reranking_expands_dense_pool_and_limits_comparator(ten_claim_records, offline, monkeypatch, rerank_top_k):
    # İlk aşamada yedinci aday, reranking ile nihai beşliğin başına taşınabilsin.
    config = config_record()
    config["reranking"] = pipeline.resolve_reranking_config(rerank_top_k, injected=True)
    inputs = ten_claim_records(config)
    before = json.dumps(config, sort_keys=True)
    embed, compare = offline
    embed.side_effect = [torch.eye(10), torch.arange(10., 0., -1.).reshape(1, -1)]
    rank = Mock(wraps=retrieval.rank_claims)
    monkeypatch.setattr(pipeline, "rank_claims", rank)
    promoted_id = "PC07" if rerank_top_k >= 7 else "PC03"

    def promote(query, matches, texts, *, top_k):
        # Sahte reranker yalnızca sıralamayı değiştirir; dense skorlar korunur.
        return [pair for pair in matches if pair[0] == promoted_id] + [
            pair for pair in matches if pair[0] != promoted_id
        ]

    rerank = Mock(side_effect=promote)
    report = invoke(
        inputs, config_record=config, rerank_top_k=rerank_top_k, rerank_fn=rerank,
        generate=Mock(return_value=response(inputs[0].units[0], "supports", [promoted_id])),
    )
    expected_pool = min(max(5, rerank_top_k), 10)
    rank.assert_called_once()
    assert rank.call_args.kwargs == {"top_k": expected_pool}
    rerank.assert_called_once()
    assert rerank.call_args.kwargs == {"top_k": rerank_top_k}
    assert rerank.call_args.args[0] == inputs[0].units[0].text
    assert [cid for cid, _ in rerank.call_args.args[1]] == [f"PC{i:02}" for i in range(1, expected_pool + 1)]
    assert rerank.call_args.args[2] == {claim.id: claim.text for claim in inputs[2].claims}
    candidates = compare.call_args.args[1]
    assert len(candidates) == 5
    expected_ids = [promoted_id, *[f"PC{i:02}" for i in range(1, 11) if f"PC{i:02}" != promoted_id]][:5]
    assert [claim.id for claim in candidates] == expected_ids
    assert list(compare.call_args.kwargs["source_context"]) == expected_ids
    assert report.results[0].evidence[0].claim_id == promoted_id
    assert json.dumps(config, sort_keys=True) == before


def test_disabled_reranking_keeps_five_dense_candidates(ten_claim_records, offline, monkeypatch):
    # Kapalı yol geniş korpusta da yalnızca beş aday alır ve config'i korur.
    config = config_record()
    before = json.dumps(config, sort_keys=True)
    inputs = ten_claim_records(config)
    embed, compare = offline
    embed.side_effect = [torch.eye(10), torch.arange(10., 0., -1.).reshape(1, -1)]
    rank = Mock(wraps=retrieval.rank_claims)
    monkeypatch.setattr(pipeline, "rank_claims", rank)
    rerank = Mock(side_effect=AssertionError("Kapalı reranker çağrılmamalı."))
    report = run_one(inputs, config_record=config, rerank_top_k=0, rerank_fn=rerank)
    rank.assert_called_once()
    assert rank.call_args.kwargs == {"top_k": 5}
    rerank.assert_not_called()
    assert [claim.id for claim in compare.call_args.args[1]] == [f"PC{i:02}" for i in range(1, 6)]
    assert json.dumps(config, sort_keys=True) == before and "reranking" not in config
    assert all(meta.config_hash == inputs[2].run_meta.config_hash for meta in report.stage_meta)
