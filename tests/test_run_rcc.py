import json
import runpy
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from rcc import evren_adapter, pipeline
from rcc.claim_extractor import SCHEMA_REPAIR_POLICY, build_claim_messages
from rcc.contracts.comparison import ComparisonReport
from rcc.contracts.llm import LLMResponse
from rcc.contracts.paper import PaperBlock, ParsedPaper


ROOT = Path(__file__).resolve().parents[1]
QUOTE = "Kanıt ilk satır.\nİkinci satır."


@pytest.fixture
def demo(tmp_path, monkeypatch):
    main = runpy.run_path(str(ROOT / "scripts/run_rcc.py"))["main"]
    project, pdf, config = (tmp_path / n for n in ("ornek-proje.md", "paper.pdf", "run.json"))
    output = tmp_path / "out"
    project.write_text("Hipotez: Bir hipotez.\n\nKatkı iddiası: Bir katkı.", encoding="utf-8")
    pdf.write_bytes(b"%PDF-offline-fixture")
    record = {
        "extraction": {"model": "test-extract", "settings": {}},
        "comparison": {"model": "test-compare", "settings": {"temperature": 0}},
        "taxonomy_version": "test", "retrieval": {"method": "dense", "embedding_model": "qwen3-embedding-8b", "top_k": 5},
        "description": "Türkçe test",
    }
    config.write_text(json.dumps(record), encoding="utf-8")
    paper = ParsedPaper(
        schema_version="0.1", paper_id=sha256(pdf.read_bytes()).hexdigest(), language="tr",
        page_count=1, parser="test", warnings=[], blocks=[PaperBlock(
            block_id="p1-b1", page=1, section_path=["Abstract"], kind="paragraph", text=QUOTE,
            in_references=False, boxes=[],
        )],
    )
    monkeypatch.setenv("EVREN_API_KEY", "offline-test-key")
    monkeypatch.setattr(evren_adapter, "urlopen", Mock(side_effect=AssertionError("HTTP yasak")))
    monkeypatch.setattr(pipeline, "embed_texts", lambda texts: torch.ones(len(texts), 1))
    monkeypatch.setitem(main.__globals__, "_parse_paper", Mock(return_value=paper))
    args = ["--project", str(project), "--paper", str(pdf), "--config", str(config), "--output-dir", str(output)]
    return main, args, config, output


def payloads():
    return [
        {"claims": [{"exact_quote": QUOTE, "claim": "Kaynak bulgusu.", "type": "finding",
                     "attribution": "own_result", "certainty": "asserted"}]},
        *[{"unit_id": unit, "relation": relation, "rationale": "Kaynak gerekçesi.", "setting_match": "same",
           "supporting_claim_ids": ["PC01"]} for unit, relation in [("H01", "supports"), ("C01", "anticipated")]],
    ]


def test_cli_success_snapshots_before_call_and_reuses_config_and_cache(demo, monkeypatch):
    main, args, config, output = demo
    expected = json.loads(config.read_text(encoding="utf-8"))
    replies = iter(payloads())

    def transport(*args, **kwargs):
        snapshot, = output.glob("config-*.json")
        assert json.loads(snapshot.read_text(encoding="utf-8")) == expected
        assert "offline-test-key" not in snapshot.read_text(encoding="utf-8")
        return LLMResponse(text=json.dumps(next(replies)), input_tokens=8, output_tokens=4)

    generate = Mock(side_effect=transport)
    monkeypatch.setattr(evren_adapter, "EvrenGenerateCall", lambda: generate)
    extract = Mock(wraps=main.__globals__["run_paper_claim_pipeline"])
    compare = Mock(wraps=main.__globals__["run_comparison_pipeline"])
    monkeypatch.setitem(main.__globals__, "run_paper_claim_pipeline", extract)
    monkeypatch.setitem(main.__globals__, "run_comparison_pipeline", compare)
    for expected_hits in ([0, 0], [1, 2]):
        assert main(args) == 0
        assert extract.call_args.kwargs["config_record"] is compare.call_args.kwargs["config_record"]
        raw = (output / "comparison-report.json").read_text(encoding="utf-8")
        report = ComparisonReport.model_validate_json(raw)
        assert report.project_id == "ornek-proje"
        assert [(r.unit_id, r.relation, r.evidence[0].quote) for r in report.results] == [
            ("H01", "supports", QUOTE), ("C01", "anticipated", QUOTE),
        ]
        markdown = (output / "comparison-report.md").read_text(encoding="utf-8")
        for r in report.results:
            assert r.relation in markdown and r.evidence[0].claim_id in markdown
        assert markdown.count(QUOTE) == 2
        assert [m.cache_hits for m in report.stage_meta] == expected_hits
        snapshot, = output.glob("config-*.json")
        assert sha256(snapshot.read_bytes()).hexdigest() == report.stage_meta[0].config_hash
    assert generate.call_count == 3


@pytest.mark.parametrize("succeed", [True, False])
def test_cli_repairs_invalid_cached_model_output_once(demo, monkeypatch, succeed):
    main, args, config, output = demo
    record = json.loads(config.read_text(encoding="utf-8"))
    stage = record["extraction"]
    stage["schema_repair"] = SCHEMA_REPAIR_POLICY
    config.write_text(json.dumps(record), encoding="utf-8")
    paper = main.__globals__["_parse_paper"].return_value
    messages = build_claim_messages(paper.blocks[0])
    valid_extract, hypothesis, contribution = payloads()
    invalid = {"claims": [{**valid_extract["claims"][0], "type": "definition"}]}
    generate = Mock(side_effect=[
        LLMResponse(json.dumps(value), 8, 4)
        for value in [invalid, valid_extract if succeed else invalid, hypothesis, contribution]
    ])
    monkeypatch.setattr(evren_adapter, "EvrenGenerateCall", lambda: generate)
    cache = output / "cache"
    client, was_hit = main.__globals__["_client_for"](stage, cache)
    client.generate(messages, model=stage["model"], settings=stage["settings"])
    assert was_hit() is False
    original, = cache.glob("*.json")
    before = original.read_bytes()
    assert (main(args) == 0) == succeed
    repair_messages = generate.call_args_list[1].args[0]
    assert repair_messages[:2] == messages
    assert "claims.0.type (literal_error)" in repair_messages[-1]["content"]
    assert original.read_bytes() == before
    assert generate.call_count == (4 if succeed else 2)
    report_path = output / "comparison-report.json"
    if succeed:
        report = ComparisonReport.model_validate_json(report_path.read_bytes())
        snapshot, = output.glob("config-*.json")
        digest = sha256(snapshot.read_bytes()).hexdigest()
        assert all(meta.config_hash == digest for meta in report.stage_meta)
        assert json.loads(snapshot.read_bytes()) == record
        meta = report.stage_meta[0]
        assert (meta.llm_calls, meta.cache_hits, meta.input_tokens, meta.output_tokens) == (2, 1, 8, 4)
    else:
        assert not report_path.exists()
        assert not (output / "comparison-report.md").exists()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(("failure", "phase"), [
    ("_parse_paper", "PDF"), ("run_paper_claim_pipeline", "claim çıkarımı"),
    ("run_comparison_pipeline", "karşılaştırma"), ("render_markdown", "Markdown render"),
])
def test_stage_failure_preserves_pair(demo, monkeypatch, capsys, existing, failure, phase):
    main, args, _, output = demo
    output.mkdir()
    names = main.__globals__["REPORT_NAMES"]
    if existing:
        for name in names:
            (output / name).write_bytes(name.encode())
    for name in ("run_paper_claim_pipeline", "run_comparison_pipeline"):
        monkeypatch.setitem(main.__globals__, name, Mock())
    monkeypatch.setitem(main.__globals__, failure, Mock(side_effect=ValueError("deneme")))
    assert main(args) != 0 and phase in capsys.readouterr().err
    for name in names:
        path = output / name
        assert path.read_bytes() == name.encode() if existing else not path.exists()


@pytest.mark.parametrize("existing", [False, True])
def test_second_replace_error_rolls_back_first(demo, monkeypatch, existing):
    main, args, _, output = demo
    output.mkdir()
    names = main.__globals__["REPORT_NAMES"]
    if existing:
        for name in names:
            (output / name).write_bytes(name.encode())
    monkeypatch.setitem(main.__globals__, "run_paper_claim_pipeline", Mock())
    monkeypatch.setitem(main.__globals__, "run_comparison_pipeline", Mock(return_value=Mock(model_dump_json=lambda **_: "{}")))
    monkeypatch.setitem(main.__globals__, "render_markdown", Mock(return_value="yeni"))
    replace = Path.replace

    def fail_second(path, dest):
        if dest == output / names[1]:
            raise OSError("deneme")
        return replace(path, dest)

    monkeypatch.setattr(Path, "replace", fail_second)
    assert main(args) != 0
    for name in names:
        path = output / name
        assert path.read_bytes() == name.encode() if existing else not path.exists()


@pytest.mark.parametrize("problem", ["settings", "retrieval", "token_field", "key_in_list", "missing_key",
                                      "invalid_project_id", "missing_pdf"])
def test_bad_inputs_stop_before_calls_or_snapshot(demo, monkeypatch, problem, capsys):
    main, args, config, output = demo
    record = json.loads(config.read_text(encoding="utf-8"))
    if problem == "settings":
        del record["comparison"]["settings"]
    elif problem == "retrieval":
        record["retrieval"]["top_k"] = 20
    elif problem == "token_field":
        record["comparison"]["settings"]["X-API-Key"] = "different-secret"
    elif problem == "key_in_list":
        record["metadata"] = ["Bearer offline-test-key"]
    elif problem == "missing_key":
        monkeypatch.delenv("EVREN_API_KEY")
    elif problem == "invalid_project_id":
        renamed = config.parent / "Invalid Name.md"
        Path(args[1]).rename(renamed)
        args[1] = str(renamed)
    else:
        Path(args[3]).unlink()
    config.write_text(json.dumps(record), encoding="utf-8")
    extract = Mock()
    monkeypatch.setitem(main.__globals__, "run_paper_claim_pipeline", extract)
    assert main(args) != 0
    extract.assert_not_called()
    assert not output.exists()
    error = capsys.readouterr().err
    assert "Hata" in error and "offline-test-key" not in error and "different-secret" not in error


@pytest.mark.parametrize("top_k", [0, 3])
def test_cli_rerank_option_and_snapshot_wiring(demo, monkeypatch, top_k):
    # CLI seçimi hem pipeline çağrısına hem çıkarımdan önceki kayda ulaşır.
    main, args, config_path, output = demo
    original = json.loads(config_path.read_bytes())
    extract = Mock(return_value=Mock())
    compare = Mock(return_value=Mock(model_dump_json=lambda **kwargs: "{}"))
    monkeypatch.setitem(main.__globals__, "run_paper_claim_pipeline", extract)
    monkeypatch.setitem(main.__globals__, "run_comparison_pipeline", compare)
    monkeypatch.setitem(main.__globals__, "render_markdown", Mock(return_value="rapor"))
    assert main([*args, "--rerank-top-k", str(top_k)]) == 0
    assert compare.call_args.kwargs["rerank_top_k"] == top_k
    saved, = output.glob("config-*.json")
    record = json.loads(saved.read_bytes())
    assert record == extract.call_args.kwargs["config_record"] == compare.call_args.kwargs["config_record"]
    assert sha256(saved.read_bytes()).hexdigest() in saved.name
    assert json.loads(config_path.read_bytes()) == original
    if top_k:
        assert record["reranking"] == pipeline.resolve_reranking_config(top_k)
    else:
        assert record == original and "reranking" not in record


def test_cli_default_reranking_is_disabled(demo, monkeypatch):
    # Bayrak verilmezse mevcut config aynen kalır ve pipeline sıfır alır.
    main, args, config, output = demo
    compare = Mock(return_value=Mock(model_dump_json=lambda **kwargs: "{}"))
    monkeypatch.setitem(main.__globals__, "run_paper_claim_pipeline", Mock())
    monkeypatch.setitem(main.__globals__, "run_comparison_pipeline", compare)
    monkeypatch.setitem(main.__globals__, "render_markdown", Mock(return_value="rapor"))
    assert main(args) == 0
    assert compare.call_args.kwargs["rerank_top_k"] == 0
    snapshot, = output.glob("config-*.json")
    assert json.loads(snapshot.read_bytes()) == json.loads(config.read_bytes())


def test_cli_negative_rerank_top_k_stops_before_config(demo, monkeypatch):
    # Argparse geçersiz K değerini hiçbir dosya veya modele erişmeden reddeder.
    main, args, _, output = demo
    read = Mock(side_effect=AssertionError("Config okunmamalı."))
    monkeypatch.setitem(main.__globals__, "_read_config", read)
    with pytest.raises(SystemExit) as caught:
        main([*args, "--rerank-top-k", "-1"])
    assert caught.value.code == 2
    read.assert_not_called()
    assert not output.exists()
