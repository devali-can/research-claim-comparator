"""Ablation, replay ve README üretimini gerçek model veya ağ kullanmadan sınar."""

import copy
import json
import runpy
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from rcc import ablation
from rcc.contracts.local_embeddings import LocalEmbbed as LocalEmbeddingConfig
from rcc.contracts.local_reranker import LocalRerankerConfig


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network_or_real_models(monkeypatch):
    # İstenmeyen indirme veya bağlantı her testte doğrudan hata verir.
    forbidden = Mock(side_effect=AssertionError("Testte ağ veya gerçek model yüklemesi yasak."))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    for cls in (AutoModel, AutoModelForSequenceClassification, AutoTokenizer):
        monkeypatch.setattr(cls, "from_pretrained", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    yield
    forbidden.assert_not_called()


@pytest.fixture
def frozen_files(tmp_path):
    # Küçük veri, hash ve replay doğrulamasını üretim korpusuna bağımlı olmadan sınar.
    corpus_path, reference_path, saved_path = [tmp_path / name for name in ("corpus.json", "reference.json", "saved.json")]
    claims = [{"id": f"PC{i:02}", "text": f"metin{i}"} for i in range(1, 7)]
    corpus_path.write_text(json.dumps({"blocks": {"p1-b1": {"claims": [{"claim": c} for c in claims]}}}), encoding="utf-8")
    corpus_hash = ablation.file_sha256(corpus_path)
    cases = [{"id": name, "query": name, "relevant": [
        {"claim_id": claims[i]["id"], "claim_text": claims[i]["text"]} for i in indices
    ]} for name, indices in (("A", (0, 3)), ("B", (1, 4)))]
    reference = {"parameters": {"claim_count": 6}, "inputs": {ablation.CORPUS_KEY: corpus_hash},
                 "claim_ids_in_order": [c["id"] for c in claims], "cases": cases}
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    dataset_hash = ablation.file_sha256(reference_path)
    saved = {"reference_sha256": dataset_hash, "input_sha256": {ablation.CORPUS_KEY: corpus_hash},
             "providers": {"evren": {"model_name": "offline-replay", "cases": [
                 {"case_id": c["id"], "query": c["query"], "gold_claim_ids": [v["claim_id"] for v in c["relevant"]],
                  "full_ranking": [[v["id"], float(6 - i)] for i, v in enumerate(claims)]} for c in cases]}}}
    saved_path.write_text(json.dumps(saved), encoding="utf-8")
    return reference_path, corpus_path, saved_path


def sample_record(method="bm25", **updates):
    # Sayılar renderer testi içindir; gerçek benchmark sonuçlarıyla karıştırılmaz.
    return {
        "run_date_utc": "2026-12-07T00:00:00+00:00", "method": method,
        "stage1_source": "live_cpu", "model_info": {}, "rrf_k0": None, "rrf_candidate_k": None,
        "rerank_top_k": 0, "case_count": 8, "claim_count": 123,
        "dataset_sha256": "d" * 64, "corpus_sha256": "c" * 64,
        "recall": {str(k): 0.5 for k in ablation.KS}, "median_case_ms": 2.0, "warm_total_ms": 16.0,
        "rerank_median_ms": None, "per_case_recall": {}, "missed_gold_ranks": {}, **updates,
    }


def test_multigold_macro_recall_at_all_requested_k():
    # Tek bir gold bulmak Hit@K=1 olsa da çoklu-gold Recall=1 anlamına gelmez.
    ranking = [(f"PC{i:02}", float(61 - i)) for i in range(1, 61)]
    cases = [{"id": "A", "relevant": [{"claim_id": f"PC{i:02}"} for i in (1, 4, 26, 51)]},
             {"id": "B", "relevant": [{"claim_id": f"PC{i:02}"} for i in (2, 11)]}]
    result = ablation.recall_metrics(cases, {"A": ranking, "B": ranking})
    assert result["recall"] == {"3": 0.375, "5": 0.5, "10": 0.5, "25": 0.75, "50": 0.875}
    assert result["per_case_recall"]["A"]["3"] == 0.25
    assert result["missed_gold_ranks"]["A"]["50"] == {"PC51": 51}


def test_bm25_short_list_has_no_fabricated_zero_score_tail():
    # Pozitif eşleşmesi olmayan gold için sıra null kalır; büyük K onu bulmuş saymaz.
    cases = [{"id": "A", "relevant": [{"claim_id": "PC01"}, {"claim_id": "PC02"}]}]
    result = ablation.recall_metrics(cases, {"A": [("PC01", 0.5)]})
    assert result["recall"] == {str(k): 0.5 for k in ablation.KS}
    assert result["missed_gold_ranks"]["A"]["50"] == {"PC02": None}


def test_frozen_inputs_and_complete_replay(frozen_files):
    ref_path, corpus_path, saved_path = frozen_files
    reference, claims, hashes = ablation.load_frozen_inputs(*frozen_files)
    rankings, info = ablation.load_replay(saved_path, "evren", reference, [c["id"] for c in claims], hashes)
    assert hashes == {"dataset_sha256": ablation.file_sha256(ref_path), "corpus_sha256": ablation.file_sha256(corpus_path)}
    assert set(rankings) == {"A", "B"} and all(len(r) == 6 for r in rankings.values())
    assert info["replay_sha256"] == ablation.file_sha256(saved_path)


@pytest.mark.parametrize(("index", "message"), [(0, "dataset_sha256"), (1, "corpus_sha256")])
def test_hash_mismatch_fails_fast(frozen_files, index, message):
    # Geçerli JSON'a yalnızca boşluk eklemek bile ham dosya hash'ini değiştirir.
    path = frozen_files[index]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=message):
        ablation.load_frozen_inputs(*frozen_files)


@pytest.mark.parametrize("problem", ["missing_file", "missing_full_ranking"])
def test_optional_base_replay_is_skipped_when_unavailable(frozen_files, problem):
    reference, claims, hashes = ablation.load_frozen_inputs(*frozen_files)
    saved_path = frozen_files[2]
    if problem == "missing_file":
        saved_path = saved_path.with_name("missing.json")
    else:
        saved = ablation.read_json(saved_path)
        del saved["providers"]["evren"]["cases"][0]["full_ranking"]
        saved_path.write_text(json.dumps(saved), encoding="utf-8")
    assert ablation.load_replay(saved_path, "evren", reference, [c["id"] for c in claims], hashes, optional=True) is None


@pytest.mark.parametrize("problem", ["duplicate", "nonfinite", "query", "gold"])
def test_replay_rejects_changed_case_or_invalid_ranking(frozen_files, problem):
    reference, claims, hashes = ablation.load_frozen_inputs(*frozen_files)
    saved_path = frozen_files[2]
    saved = ablation.read_json(saved_path)
    case = saved["providers"]["evren"]["cases"][0]
    if problem == "duplicate":
        case["full_ranking"][-1] = case["full_ranking"][0]
    elif problem == "nonfinite":
        case["full_ranking"][0][1] = float("nan")
    elif problem == "query":
        case["query"] = "değişmiş"
    else:
        case["gold_claim_ids"] = ["PC06"]
    saved_path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError):
        ablation.load_replay(saved_path, "evren", reference, [c["id"] for c in claims], hashes)


def test_measurement_excludes_warmup_and_uses_case_median(frozen_files):
    reference, claims, hashes = ablation.load_frozen_inputs(*frozen_files)
    rankings, _ = ablation.load_replay(frozen_files[2], "evren", reference, [c["id"] for c in claims], hashes)
    stage1 = Mock(side_effect=lambda c: rankings[c["id"]])
    ticks = iter([0.0, 100.0, 100.0, 100.002, 100.002, 100.006])
    row = ablation.measure_method("test", stage1, reference, {c["id"]: c["text"] for c in claims},
                                 sample_record(), clock=lambda: next(ticks))
    assert stage1.call_count == 3  # Bir ısınma ve iki ölçülen vaka.
    assert row["warm_total_ms"] == pytest.approx(6.0)
    assert row["median_case_ms"] == pytest.approx(3.0)
    assert row["rerank_median_ms"] is None


def test_reranking_uses_shared_production_function_and_keeps_recall_ceiling(frozen_files):
    reference, claims, hashes = ablation.load_frozen_inputs(*frozen_files)
    rankings, _ = ablation.load_replay(frozen_files[2], "evren", reference, [c["id"] for c in claims], hashes)
    score = Mock(side_effect=lambda q, passages: [float(text[-1]) for text in passages])
    row = ablation.measure_method(
        "test", lambda c: rankings[c["id"]], reference, {c["id"]: c["text"] for c in claims},
        sample_record(rerank_top_k=25), score_fn=score,
    )
    assert score.call_count == 3 and row["rerank_median_ms"] >= 0
    assert row["full_rankings"]["A"][0][0] == "PC06"
    assert row["recall"]["25"] == row["recall"]["50"] == 1.0


def test_jsonl_roundtrip_overwrite_append_and_content_hash(tmp_path):
    path = tmp_path / "runs.jsonl"
    row = sample_record()
    ablation.write_runs(path, [row])
    assert ablation.read_runs(path) == [ablation.seal_record(row)]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
    ablation.write_runs(path, [sample_record("dense_evren", stage1_source="saved_replay")], overwrite=False)
    assert len(ablation.read_runs(path)) == 2
    ablation.write_runs(path, [row])
    assert len(ablation.read_runs(path)) == 1
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["recall"]["5"] = 1.0
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="record_sha256"):
        ablation.read_runs(path)


def test_readme_marker_update_is_deterministic_and_preserves_outside_text(tmp_path):
    path = tmp_path / "README.md"
    path.write_text(f"Önsöz\n{ablation.TABLE_START}\neski tablo\n{ablation.TABLE_END}\nSonsöz", encoding="utf-8")
    rows = [sample_record("dense_evren_rerank25", stage1_source="saved_replay", rerank_top_k=25),
            sample_record(), sample_record("dense_evren", stage1_source="saved_replay")]
    before = copy.deepcopy(rows)
    ablation.update_readme(path, rows)
    first = path.read_bytes()
    ablation.update_readme(path, list(reversed(rows)))
    assert path.read_bytes() == first and rows == before
    text = first.decode("utf-8")
    assert text.startswith("Önsöz\n") and text.endswith("\nSonsöz")
    assert "(replay + rerank)" in text and "(replay)" in text
    assert "d" * 64 in text and "12.5 yüzde puan" in text


@pytest.mark.parametrize("content", ["marker yok", ablation.TABLE_END + ablation.TABLE_START,
                                      ablation.TABLE_START * 2 + ablation.TABLE_END])
def test_invalid_readme_markers_fail_without_modifying_file(tmp_path, content):
    path = tmp_path / "README.md"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="marker"):
        ablation.update_readme(path, [sample_record()])
    assert path.read_text(encoding="utf-8") == content


def test_renderer_rejects_mixed_dataset_versions():
    with pytest.raises(ValueError, match="aynı veri"):
        ablation.render_table([sample_record(), sample_record("dense_evren", dataset_sha256="e" * 64)])


@pytest.mark.parametrize("with_base", [True, False])
def test_runner_all_methods_are_offline_and_readme_comes_from_jsonl(tmp_path, monkeypatch, with_base):
    # Gerçek dondurulmuş kayıtlar, yalnızca sahte encoder ve puanlayıcı ile birleştirilir.
    script = runpy.run_path(str(ROOT / "scripts/run_ablation.py"))
    main = script["main"]
    embedder = SimpleNamespace(
        config=LocalEmbeddingConfig(max_length=512), model=SimpleNamespace(config=SimpleNamespace()),
        embed_passages=Mock(side_effect=lambda texts: torch.ones(len(texts), 2)),
        embed_queries=Mock(return_value=torch.ones(1, 2)),
    )
    reranker = SimpleNamespace(
        config=LocalRerankerConfig(max_length=512), model=SimpleNamespace(config=SimpleNamespace()),
        score_pairs=Mock(side_effect=lambda q, passages: [float(len(p)) for p in passages]),
    )
    load_embedding, load_reranking = Mock(return_value=embedder), Mock(return_value=reranker)
    monkeypatch.setitem(main.__globals__, "load_embedder", load_embedding)
    monkeypatch.setitem(main.__globals__, "load_reranker", load_reranking)
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    output, readme = tmp_path / "runs.jsonl", tmp_path / "README.md"
    args = ["--output", str(output), "--readme", str(readme), "--update-readme"]
    if not with_base:
        args += ["--base-replay", str(tmp_path / "missing.json")]
    assert main(args) == 0
    rows = ablation.read_runs(output)
    expected = set(ablation.METHODS) - (set() if with_base else {"dense_e5_base"})
    assert {row["method"] for row in rows} == expected
    assert all(row["evren_api_calls"] == 0 for row in rows)
    assert all(row["rrf_candidate_k"] == 123 for row in rows if row["rrf_k0"])
    assert ablation.render_table(rows) in readme.read_text(encoding="utf-8")
    assert all(row["stage1_source"] == "saved_replay" for row in rows if "evren" in row["method"])
    assert all(row["model_info"]["embedding"]["max_length"] == 512 for row in rows if "e5_small" in row["method"])
    load_embedding.assert_called_once()
    load_reranking.assert_called_once()


@pytest.mark.parametrize(("name", "model_cls"), [("load_embedder", AutoModel), ("load_reranker", AutoModelForSequenceClassification)])
def test_local_model_loaders_explicitly_forbid_downloads(monkeypatch, name, model_cls):
    # Üretim sınıfına model yüklemeden önce local_files_only=True zorunludur.
    script = runpy.run_path(str(ROOT / "scripts/run_ablation.py"))
    tokenizer, model = Mock(), torch.nn.Linear(2, 2)
    load_tokenizer, load_model = Mock(return_value=tokenizer), Mock(return_value=model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(model_cls, "from_pretrained", load_model)
    instance = script[name]()
    assert instance.model is model and not model.training
    assert load_tokenizer.call_args.kwargs["local_files_only"] is True
    assert load_model.call_args.kwargs["local_files_only"] is True
    assert instance.config.max_length == 512


def test_runner_network_guard_blocks_connections():
    script = runpy.run_path(str(ROOT / "scripts/run_ablation.py"))
    with script["offline_only"](), pytest.raises(RuntimeError, match="ağ erişimi yasak"):
        socket.create_connection(("example.invalid", 443))


def test_runner_hash_failure_happens_before_model_loading(tmp_path, monkeypatch, capsys):
    script = runpy.run_path(str(ROOT / "scripts/run_ablation.py"))
    main = script["main"]
    load = Mock(side_effect=AssertionError("Hash doğrulanmadan model yüklenmemeli."))
    monkeypatch.setitem(main.__globals__, "load_embedder", load)
    path = tmp_path / "changed-reference.json"
    path.write_bytes((ROOT / "reports/hybrid-retrieval-reference.json").read_bytes() + b"\n")
    assert main(["--reference", str(path)]) == 1
    load.assert_not_called()
    assert "dataset_sha256" in capsys.readouterr().err
