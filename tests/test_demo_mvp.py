"""MVP demosunu sahte embedding ve logitlerle, tamamen internetsiz doğrular."""

import json
import os
import runpy
import socket
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network_or_real_models(monkeypatch):
    # Gerçek model, indirme veya bağlantı girişimi test hatasıdır.
    forbidden = Mock(side_effect=AssertionError("Unit testte ağ veya gerçek model yüklemesi yasak."))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    for cls in (AutoTokenizer, AutoModel, AutoModelForSequenceClassification):
        monkeypatch.setattr(cls, "from_pretrained", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    yield
    forbidden.assert_not_called()


@pytest.fixture
def demo():
    return runpy.run_path(str(ROOT / "scripts/demo_mvp.py"))


@pytest.fixture
def inputs(tmp_path):
    # Dense sırası 1..10; reranker üç gold adayı 7,9,2 sırasıyla başa taşır.
    claims = []
    for i in range(1, 11):
        cid = f"PC{i:02}"
        claims.append({"id": cid, "text": f"Claim {cid}", "evidence": [
            {"quote_verified": False, "quote": "DOĞRULANMAMIŞ ALINTI", "page": 99, "section_path": []},
            {"quote_verified": True, "quote": f"Kaynak {cid}: doğrulanmış kanıt | hücre.",
             "page": i, "section_path": ["Deney", "Sonuçlar"]},
        ]})
    corpus_path, reference_path = tmp_path / "corpus.json", tmp_path / "reference.json"
    corpus_path.write_text(json.dumps({"blocks": {"p1-b1": {"claims": [{"claim": c} for c in claims]}}}), encoding="utf-8")
    reference = {
        "parameters": {"claim_count": len(claims)}, "claim_ids_in_order": [c["id"] for c in claims],
        "cases": [{"id": "D05", "query": "Referans karşıt kanıt sorgusu.",
                   "relevant": [{"claim_id": cid} for cid in ("PC02", "PC07", "PC09")]},
                  {"id": "D06", "query": "İkinci sorgu.", "relevant": [{"claim_id": "PC01"}]}],
    }
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    passage = Mock(return_value=torch.eye(10))
    query = Mock(return_value=torch.arange(10., 0., -1.).reshape(1, -1))
    score_map = {f"Claim PC{i:02}": float(-i) for i in range(1, 11)}
    score_map.update({"Claim PC07": 100.0, "Claim PC09": 90.0, "Claim PC02": 80.0})
    score = Mock(side_effect=lambda q, passages: [score_map[p] for p in passages])
    return {
        "reference_path": reference_path, "corpus_path": corpus_path,
        "output": tmp_path / "demo.md", "embed_fns": (passage, query), "score_fn": score,
    }


def test_reference_d05_rank_changes_gold_and_multigold_recall(demo, inputs):
    result = demo["run_mvp_demo"](**inputs)
    assert [r["claim_id"] for r in result["before"]] == ["PC01", "PC02", "PC03", "PC04", "PC05"]
    assert [r["claim_id"] for r in result["after"]] == ["PC07", "PC09", "PC02", "PC01", "PC03"]
    assert [(r["old_rank"], r["new_rank"], r["rank_change"]) for r in result["after"][:3]] == [(7, 1, 6), (9, 2, 7), (2, 3, -1)]
    assert [r["gold"] for r in result["after"]] == [True, True, True, False, False]
    assert result["after"][0]["rerank_score"] == 100.0
    before_scores = {r["claim_id"]: r["dense_score"] for r in result["before"]}
    assert result["after"][2]["dense_score"] == before_scores["PC02"]
    for k in ("3", "5"):
        assert result["recall"][k]["before"] == pytest.approx(1 / 3)
        assert result["recall"][k]["after"] == 1.0
        assert result["recall"][k]["delta"] == pytest.approx(2 / 3)
    assert result["offline"] is True and result["evren_api_calls"] == 0
    assert result["claim_count"] == result["scored_count"] == 10
    assert result["timings_ms"]["model_loading_ms"] == 0
    assert all(value >= 0 for value in result["timings_ms"].values())
    inputs["embed_fns"][1].assert_called_once_with(["Referans karşıt kanıt sorgusu."])
    inputs["score_fn"].assert_called_once()
    assert len(inputs["score_fn"].call_args.args[1]) == 10


def test_markdown_and_terminal_contain_comparison_gold_movement_and_verified_source(demo, inputs):
    result = demo["run_mvp_demo"](**inputs)
    markdown = inputs["output"].read_text(encoding="utf-8")
    terminal = demo["format_terminal"](result)
    assert str(inputs["output"].resolve()) == result["output"]
    for text in (markdown, terminal):
        assert "Rerank Kapalı (e5-small)" in text and "Rerank@25" in text
        assert "7 -> 1 (+6)" in text and "PC07 [GOLD]" in text
        assert "Kaynak PC07: doğrulanmış kanıt | hücre." in text
        assert "Sonuçlar" in text and "R@3: 0.3333 -> 1.0000" in text
        assert "DOĞRULANMAMIŞ ALINTI" not in text
    assert "Sayfa (page): 7" in markdown and "Sayfa: 7" in terminal
    assert result["after"][0]["evidence"] == {
        "page": 7, "section_path": ["Deney", "Sonuçlar"], "quote": "Kaynak PC07: doğrulanmış kanıt | hücre.",
    }


def test_custom_query_overrides_case_and_skips_gold_metrics(demo, inputs):
    query = "  Özel sorgu | <etiket>  "
    result = demo["run_mvp_demo"](**inputs, case_id="geçersiz ama kullanılmıyor", query=query)
    assert result["case_id"] is None and result["recall"] is None and result["query"] == query
    assert all(row["gold"] is None for row in result["after"])
    markdown = inputs["output"].read_text(encoding="utf-8")
    assert "Özel sorgu: gold referansı bulunmadığından" in markdown
    assert "&lt;etiket&gt;" in markdown and "[GOLD]" not in markdown
    assert "Kaynak PC07" in markdown and "Rerank Kapalı" in markdown
    inputs["embed_fns"][1].assert_called_once_with([query])


def test_invalid_case_lists_available_ids_before_model_or_embedding(demo, inputs, monkeypatch):
    load = Mock(side_effect=AssertionError("Geçersiz vakada model yüklenmemeli."))
    monkeypatch.setitem(demo["run_mvp_demo"].__globals__, "load_embed_fns", load)
    with pytest.raises(ValueError, match="Mevcut ID'ler: D05, D06"):
        demo["run_mvp_demo"](**inputs, case_id="UNKNOWN")
    load.assert_not_called()
    inputs["embed_fns"][0].assert_not_called()
    inputs["score_fn"].assert_not_called()
    assert not inputs["output"].exists()


@pytest.mark.parametrize("name", ["top_k", "rerank_top_k", "max_length"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_limits_fail_fast(demo, inputs, name, value):
    with pytest.raises(ValueError, match=name):
        demo["run_mvp_demo"](**inputs, **{name: value})
    inputs["embed_fns"][0].assert_not_called()
    inputs["score_fn"].assert_not_called()
    assert not inputs["output"].exists()


@pytest.mark.parametrize("query", ["", "   ", False, 123])
def test_empty_or_invalid_query_fails_before_embedding(demo, inputs, query):
    with pytest.raises(ValueError, match="query"):
        demo["run_mvp_demo"](**inputs, query=query)
    inputs["embed_fns"][0].assert_not_called()


def test_recall_uses_full_ranking_even_when_only_two_results_are_displayed(demo, inputs):
    result = demo["run_mvp_demo"](**inputs, top_k=2)
    assert len(result["before"]) == len(result["after"]) == 2
    assert result["recall"]["3"]["after"] == result["recall"]["5"]["after"] == 1.0


def test_unscored_tail_has_no_fabricated_rerank_logits(demo, inputs):
    result = demo["run_mvp_demo"](**inputs, top_k=8, rerank_top_k=3)
    assert len(inputs["score_fn"].call_args.args[1]) == 3
    assert all(row["rerank_score"] is None for row in result["after"][3:])
    assert "puanlanmadı" in inputs["output"].read_text(encoding="utf-8")


def test_report_cannot_overwrite_input(demo, inputs):
    original = inputs["corpus_path"].read_bytes()
    with pytest.raises(ValueError, match="üzerine yazamaz"):
        demo["run_mvp_demo"](**{**inputs, "output": inputs["corpus_path"]})
    assert inputs["corpus_path"].read_bytes() == original
    inputs["embed_fns"][0].assert_not_called()


def test_default_offline_guard_sets_environment_before_work_and_restores_it(demo, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    with demo["model_access"]():
        assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
        with pytest.raises(RuntimeError, match="ağ erişimi yasak"):
            socket.create_connection(("example.invalid", 443))
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "0"


@pytest.mark.parametrize(("loader", "model_cls"), [("load_embed_fns", AutoModel), ("load_score_fn", AutoModelForSequenceClassification)])
@pytest.mark.parametrize("allow_online", [False, True])
def test_model_loaders_forward_length_and_offline_policy(demo, monkeypatch, loader, model_cls, allow_online):
    # Sadece loader argümanları sınanır; gerçek from_pretrained çağrısı yapılmaz.
    model, tokenizer = torch.nn.Linear(2, 2), Mock()
    load_model, load_tokenizer = Mock(return_value=model), Mock(return_value=tokenizer)
    monkeypatch.setattr(model_cls, "from_pretrained", load_model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    backend = demo[loader](73, allow_online)
    owner = backend[0].__self__ if loader == "load_embed_fns" else backend.__self__
    assert owner.config.max_length == 73 and owner.config.batch_size == 4
    assert owner.model is model and not model.training
    assert load_model.call_args.kwargs["local_files_only"] is (not allow_online)
    assert load_tokenizer.call_args.kwargs["local_files_only"] is (not allow_online)


def test_cli_defaults_and_custom_query_write_report_without_models(demo, inputs, monkeypatch, capsys):
    main, run = demo["main"], demo["run_mvp_demo"]

    def injected_run(**kwargs):
        return run(**{**inputs, **kwargs})

    injected = Mock(side_effect=injected_run)
    monkeypatch.setitem(main.__globals__, "run_mvp_demo", injected)
    assert main(["--query", "Türkçe özel sorgu.", "--output", str(inputs["output"])]) == 0
    assert injected.call_args.kwargs == {
        "case_id": "D05", "query": "Türkçe özel sorgu.", "top_k": 5, "rerank_top_k": 25,
        "max_length": 512, "output": str(inputs["output"]), "allow_online": False,
    }
    out = capsys.readouterr().out
    assert "TAM ÇEVRİMDIŞI" in out and "EVREN isteği: 0" in out
    assert str(inputs["output"].resolve()) in out and inputs["output"].is_file()


def test_cli_invalid_case_returns_clean_error_without_loading(demo, inputs, monkeypatch, capsys):
    main, run = demo["main"], demo["run_mvp_demo"]
    monkeypatch.setitem(main.__globals__, "run_mvp_demo", lambda **kwargs: run(**{**inputs, **kwargs}))
    assert main(["--case-id", "BAD"]) == 1
    error = capsys.readouterr().err
    assert "ValueError" in error and "D05, D06" in error and "Traceback" not in error
    inputs["embed_fns"][0].assert_not_called()
