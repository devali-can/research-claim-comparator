"""Cross-encoder yaşam döngüsü ve iki aşamalı sıralama için internetsiz testler."""

import copy
import runpy
import socket
import urllib.request
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from rcc import evren_adapter, local_embeddings, local_reranker
# Config sözleşmesi taşındı; eski dışa aktarım ayrıca doğrulanır.
from rcc.contracts.local_reranker import LocalRerankerConfig
from rcc.local_reranker import LocalReranker, rerank_candidates, rerank_claims
from rcc.retrieval import rank_claims


class DummyCrossTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, queries, passages, *, padding, truncation, max_length, return_tensors):
        # Ham sorgu ve pasajların doğru çiftler halinde geldiğini kaydet.
        assert padding is True and truncation is True and return_tensors == "pt"
        assert len(queries) == len(passages)
        self.calls.append({"queries": list(queries), "passages": list(passages), "max_length": max_length})
        ids = torch.tensor([[len(query), len(passage)] for query, passage in zip(queries, passages)])
        ids = ids[:, :max_length]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class DummySequenceClassifier(torch.nn.Module):
    def __init__(self, *, invalid=None):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float64))
        self.invalid = invalid
        self.states = []

    def forward(self, input_ids, attention_mask):
        self.states.append((self.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        # Float64 çıktı, üretim kodundaki CPU float32 dönüşümünü de sınar.
        logits = input_ids.double().sum(dim=1, keepdim=True) + self.bias
        if self.invalid in {"nan", "inf", "-inf"}:
            logits[:] = float(self.invalid)
        elif self.invalid == "overflow":
            logits[:] = 1e300
        elif self.invalid == "multiclass":
            logits = logits.expand(-1, 2)
        elif self.invalid == "flat":
            logits = logits.squeeze(-1)
        elif self.invalid == "wrong_count":
            logits = logits[:0]
        elif self.invalid == "not_tensor":
            logits = [[1.0]]
        return SimpleNamespace(logits=logits)


@pytest.fixture(autouse=True)
def offline_and_isolated(monkeypatch):
    # Her testte önbelleği sıfırla; indirme ve socket bağlantısı doğrudan hata olsun.
    local_reranker._get_cached_reranker.cache_clear()
    forbidden = Mock(side_effect=AssertionError("Testte ağ veya model indirmesi yasak."))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(local_reranker.AutoTokenizer, "from_pretrained", forbidden)
    monkeypatch.setattr(local_reranker.AutoModelForSequenceClassification, "from_pretrained", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(evren_adapter, "urlopen", forbidden)
    try:
        yield
    finally:
        local_reranker._get_cached_reranker.cache_clear()
        forbidden.assert_not_called()


@pytest.fixture
def reranker():
    model = DummySequenceClassifier()
    assert model.training is True
    return LocalReranker(LocalRerankerConfig(batch_size=2), tokenizer=DummyCrossTokenizer(), model=model)


def test_config_defaults_and_frozen_guard():
    config = LocalRerankerConfig()
    assert local_reranker.LocalRerankerConfig is LocalRerankerConfig
    assert config.model_name == "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    assert (config.device, config.max_length, config.batch_size) == ("cpu", 512, 16)
    with pytest.raises(FrozenInstanceError):
        config.batch_size = 2


@pytest.mark.parametrize("updates", [
    {"model_name": ""}, {"model_name": "   "}, {"model_name": None},
    {"device": "cuda"}, {"device": "mps"}, {"device": None},
    {"max_length": 0}, {"max_length": -1}, {"max_length": True}, {"max_length": 1.5},
    {"batch_size": 0}, {"batch_size": -1}, {"batch_size": False}, {"batch_size": "16"},
])
def test_config_rejects_invalid_values(updates):
    with pytest.raises(ValueError):
        LocalRerankerConfig(**updates)


@pytest.mark.parametrize(("query", "passages"), [
    ("", ["x"]), ("   ", ["x"]), (None, ["x"]), (123, ["x"]),
    (b"query", ["x"]), ("q", "text"), ("q", b"text"), ("q", []),
    ("q", ["   "]), ("q", [""]), ("q", [123]), ("q", None), ("q", iter(["x"])),
])
def test_invalid_query_and_passages_fail_before_tokenization(reranker, query, passages):
    # Korunan sarmalayıcı, çekirdeğe veya model yüklemesine geçmeden doğrular.
    with pytest.raises(ValueError):
        local_reranker.score_pairs(query, passages)
    assert reranker.tokenizer.calls == [] and reranker.model.states == []


def test_valid_tuple_preserves_original_texts():
    passages = (" ilk pasaj ", "ikinci pasaj")
    assert local_reranker._validate_query_and_passages(" sorgu ", passages) == list(passages)


@pytest.mark.parametrize(("query", "passages"), [("", ["x"]), ("q", []), ("q", [None]), ("q", "x")])
def test_standalone_input_validation_remains_available(query, passages):
    # Çekirdek TODO olsa da bağımsız girdi doğrulayıcısı çalışmaya devam eder.
    with pytest.raises(ValueError):
        local_reranker._validate_query_and_passages(query, passages)


def test_batching_eval_inference_and_determinism(reranker):
    passages = ["a", "bb", "ccc", "dddd", "eeeee"]
    first = reranker.score_pairs("soru", passages)
    second = reranker.score_pairs("soru", tuple(passages))
    assert first == second == [5.25, 6.25, 7.25, 8.25, 9.25]
    assert all(type(score) is float for score in first)
    assert reranker.model.training is False and reranker.model.bias.device.type == "cpu"
    assert reranker.model.states == [(False, False, True)] * 6
    assert [len(item["passages"]) for item in reranker.tokenizer.calls] == [2, 2, 1] * 2
    assert all(item["queries"] == ["soru"] * len(item["passages"]) for item in reranker.tokenizer.calls)
    assert all(item["max_length"] == 512 for item in reranker.tokenizer.calls)


@pytest.mark.parametrize(("batch_size", "expected_lengths"), [(2, [2, 2, 1]), (1, [1, 1, 1, 1, 1])])
def test_score_pairs_uses_configured_batches_and_tokenizer_limits(monkeypatch, batch_size, expected_lengths):
    # Tek elemanlık batch de liste üretmeli; özel uzunluk sınırı her çağrıya geçmeli.
    config = LocalRerankerConfig(batch_size=batch_size, max_length=37)
    tokenizer, model = DummyCrossTokenizer(), DummySequenceClassifier()
    forward = Mock(wraps=model.forward)
    monkeypatch.setattr(model, "forward", forward)
    instance = LocalReranker(config, tokenizer=tokenizer, model=model)
    passages = ["a", "bb", "ccc", "dddd", "eeeee"]
    scores = instance.score_pairs("soru", passages)
    assert scores == [5.25, 6.25, 7.25, 8.25, 9.25]
    assert len(scores) == len(passages) and all(type(score) is float for score in scores)
    assert len(tokenizer.calls) == forward.call_count == len(expected_lengths)
    assert [len(item["passages"]) for item in tokenizer.calls] == expected_lengths
    assert [invocation.kwargs["input_ids"].shape[0] for invocation in forward.call_args_list] == expected_lengths
    assert [text for item in tokenizer.calls for text in item["passages"]] == passages
    assert all(item["queries"] == ["soru"] * len(item["passages"]) for item in tokenizer.calls)
    assert all(item["max_length"] == config.max_length for item in tokenizer.calls)
    assert model.states == [(False, False, True)] * len(expected_lengths)


@pytest.mark.parametrize("invalid", ["nan", "inf", "-inf", "overflow", "multiclass", "flat", "wrong_count", "not_tensor"])
def test_invalid_logits_fail_fast(invalid):
    # Sonlu float64 değerin float32'ye dönüşürken taşması da reddedilmelidir.
    reranker = LocalReranker(tokenizer=DummyCrossTokenizer(), model=DummySequenceClassifier(invalid=invalid))
    with pytest.raises(ValueError):
        reranker.score_pairs("soru", ["pasaj"])


def test_optional_dependencies_are_loaded_only_at_construction(monkeypatch):
    tokenizer, model = DummyCrossTokenizer(), DummySequenceClassifier()
    load_tokenizer, load_model = Mock(return_value=tokenizer), Mock(return_value=model)
    monkeypatch.setattr(local_reranker.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(local_reranker.AutoModelForSequenceClassification, "from_pretrained", load_model)
    instance = LocalReranker()
    load_tokenizer.assert_called_once_with(LocalRerankerConfig().model_name)
    load_model.assert_called_once_with(LocalRerankerConfig().model_name)
    assert instance.model is model and model.training is False


def test_equivalent_configs_share_one_cached_constructor(monkeypatch):
    constructor = Mock(side_effect=lambda config: SimpleNamespace(config=config))
    monkeypatch.setattr(local_reranker, "LocalReranker", constructor)
    first = local_reranker.get_local_reranker(None)
    assert first is local_reranker.get_local_reranker(LocalRerankerConfig())
    info = local_reranker._get_cached_reranker.cache_info()
    assert (info.hits, info.misses, info.currsize, info.maxsize) == (1, 1, 1, 2)
    constructor.assert_called_once_with(LocalRerankerConfig())
    local_reranker._get_cached_reranker.cache_clear()
    assert local_reranker.get_local_reranker() is not first


def test_module_score_pairs_reuses_cache_and_validates_before_loading(monkeypatch):
    score = Mock(return_value=[0.5])
    constructor = Mock(return_value=SimpleNamespace(score_pairs=score))
    monkeypatch.setattr(local_reranker, "LocalReranker", constructor)
    with pytest.raises(ValueError):
        local_reranker.score_pairs("   ", ["pasaj"])
    constructor.assert_not_called()
    assert local_reranker.score_pairs("q", ("pasaj",)) == [0.5]
    local_reranker.score_pairs("q", ["pasaj"], config=LocalRerankerConfig())
    constructor.assert_called_once_with(LocalRerankerConfig())
    assert score.call_args_list == [call("q", ["pasaj"])] * 2


def test_reranking_preserves_tail_dense_scores_and_stable_ties():
    # Gerçek dense ranker çıktısının yalnızca ilk üç adayı yer değiştirsin.
    dense = rank_claims(torch.tensor([[1.0, 0.0]]), torch.tensor([
        [1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0], [-1.0, 0.0],
    ]), ["PC01", "PC02", "PC03", "PC04", "PC05"], top_k=5)
    before = copy.deepcopy(dense)
    result = rerank_claims(dense, [0.2, 0.9, 0.9])
    assert result == [dense[1], dense[2], dense[0], *dense[3:]]
    assert dense == before
    assert rerank_claims(dense, []) == dense


@pytest.mark.parametrize("scores", [[float("nan")], [float("inf")], [True], ["1"], [1.0, 2.0]])
def test_reranking_rejects_invalid_scores(scores):
    with pytest.raises(ValueError):
        rerank_claims([("PC01", 0.5)], scores)


def test_shared_reranking_preserves_tail_dense_scores_and_stable_ties():
    # Ortak Top-K çekirdeğinin hedef sözleşmesi, gerçek model olmadan sınanır.
    dense = [("PC01", 0.9), ("PC02", 0.8), ("PC03", 0.7), ("PC04", 0.6)]
    texts = {cid: f" {cid} ham metni " for cid, _ in dense}
    before = copy.deepcopy((dense, texts))
    scores_out = {}
    score = Mock(return_value=[0.2, 0.9, 0.9])
    result = rerank_candidates(" ham sorgu ", dense, texts, top_k=3, score_fn=score, scores_out=scores_out)
    score.assert_called_once_with(" ham sorgu ", [texts[cid] for cid, _ in dense[:3]])
    assert result == [dense[1], dense[2], dense[0], dense[3]]
    assert (dense, texts) == before
    assert scores_out == {"PC01": 0.2, "PC02": 0.9, "PC03": 0.9}


@pytest.mark.parametrize(("dense", "top_k"), [([], 3), ([("PC01", 0.8)], 0)])
def test_shared_reranking_empty_or_disabled_never_scores(dense, top_k):
    # Çekirdek tamamlandığında boş veya kapalı çağrı modeli yüklememelidir.
    score = Mock(side_effect=AssertionError("Puanlama yapılmamalı."))
    assert rerank_candidates("sorgu", dense, {"PC01": "pasaj"}, top_k=top_k, score_fn=score) == dense
    score.assert_not_called()


@pytest.mark.parametrize("top_k", [1, 99])
def test_shared_reranking_default_scorer_and_k_clamping(monkeypatch, top_k):
    # Enjeksiyonsuz yol ortak sarmalayıcıyı kullanır; K aday sayısını aşamaz.
    score = Mock(return_value=[0.5])
    monkeypatch.setattr(local_reranker, "score_pairs", score)
    assert rerank_candidates("sorgu", [("PC01", 0.8)], {"PC01": "pasaj"}, top_k=top_k) == [("PC01", 0.8)]
    score.assert_called_once_with("sorgu", ["pasaj"])


@pytest.mark.parametrize("scores", [[], [0.2, 0.3], [float("nan")], [float("inf")], [True], ["1"]])
def test_shared_reranking_rejects_invalid_score_count_or_values(scores):
    # Eksik veya fazla skorlar ve sonlu olmayan logitler sessizce kabul edilmez.
    with pytest.raises(ValueError):
        rerank_candidates("sorgu", [("PC01", 0.8)], {"PC01": "pasaj"}, top_k=1,
                          score_fn=Mock(return_value=scores))


@pytest.mark.parametrize("top_k", [-1, True, 1.5])
def test_shared_reranking_rejects_invalid_k_before_scoring(top_k):
    # K doğrulaması puanlayıcıdan önce gerçekleşmelidir.
    score = Mock(side_effect=AssertionError("Puanlama yapılmamalı."))
    with pytest.raises(ValueError, match="top_k"):
        rerank_candidates("sorgu", [("PC01", 0.8)], {"PC01": "pasaj"}, top_k=top_k, score_fn=score)
    score.assert_not_called()


@pytest.mark.parametrize("top_k", [0, 2, 99])
def test_benchmark_optional_reranking_and_metadata(monkeypatch, top_k):
    # Kapalı yol modeli yüklemez; açık yol yalnızca dense ilk K metni puanlar.
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/eval_local_embeddings.py"))
    embedder = SimpleNamespace(
        embed_passages=Mock(return_value=torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])),
        embed_queries=Mock(return_value=torch.tensor([[1.0, 0.0]])),
    )
    monkeypatch.setattr(local_embeddings, "get_local_embedder", Mock(return_value=embedder))
    score = Mock(side_effect=lambda query, passages: [float({"a": 0, "b": 1, "c": 2}[p]) for p in passages])
    get_reranker = Mock(return_value=SimpleNamespace(score_pairs=score))
    monkeypatch.setattr(local_reranker, "get_local_reranker", get_reranker)
    reference = {"cases": [{"id": f"D{i:02}", "kind": "offline", "query": "raw query",
                             "relevant": [{"claim_id": "PC02"}]} for i in range(8)]}
    claims = [SimpleNamespace(id=f"PC{i:02}", text=text) for i, text in enumerate(["a", "b", "c"], 1)]
    result = script["evaluate_provider"]("local", reference, claims, 2, 512, rerank_top_k=top_k)
    assert result["rerank_top_k"] == top_k
    if top_k == 0:
        get_reranker.assert_not_called()
        score.assert_not_called()
        assert result["reranker_cold_start_ms"] is None
        expected = ["PC01", "PC02", "PC03"]
    else:
        get_reranker.assert_called_once_with(LocalRerankerConfig())
        assert score.call_args_list == [call("raw query", ["a", "b", "c"][:top_k])] * 8
        assert result["reranker_model"] == LocalRerankerConfig().model_name
        assert result["reranker_cold_start_ms"] >= 0
        expected = ["PC02", "PC01", "PC03"] if top_k == 2 else ["PC03", "PC02", "PC01"]
    for case in result["cases"]:
        assert [cid for cid, _ in case["full_ranking"]] == expected
        assert case["rankings"]["3"] == case["full_ranking"][:3]
        assert case["latency_ms"] >= case["rerank_latency_ms"] >= 0
        if top_k:
            assert case["full_ranking"][top_k:] == case["dense_full_ranking"][top_k:]


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_benchmark_invalid_rerank_top_k_fails_before_loading(value):
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/eval_local_embeddings.py"))
    with pytest.raises(ValueError, match="rerank_top_k"):
        script["evaluate_provider"]("local", {}, [], 32, 512, rerank_top_k=value)
