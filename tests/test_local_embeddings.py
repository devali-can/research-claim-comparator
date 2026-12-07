"""Yerel embedding sözleşmesini ve pipeline bağlantısını ağ kullanmadan sınar."""

import copy
import json
import runpy
import socket
import urllib.request
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from rcc import evren_adapter, local_embeddings, pipeline
from rcc.contracts.claims import ExtractionCoverage, PaperClaim, PaperClaimSet
from rcc.contracts.common import RunMeta
from rcc.contracts.evidence import Evidence
from rcc.contracts.llm import LLMResponse
from rcc.contracts.paper import PaperBlock, ParsedPaper
from rcc.contracts.project import ProjectUnit, ResearchProject
from rcc.llm_client import LLMClient
from rcc.local_embeddings import LocalEmbeddingConfig, LocalEmbedder


class DummyTokenizer:
    """Sözcükleri kararlı kimliklere çevirir; yalnızca batch içindeki en uzuna pad eder."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
        assert padding is True and truncation is True and return_tensors == "pt"
        # Padding kimliği 0; özel tokenlar boş metinde bile gerçek konumu temsil eder.
        rows = [([101] + [sum(word.encode("utf-8")) % 97 + 1 for word in text.split()]
                 + [102])[:max_length] for text in texts]
        width = max(map(len, rows))
        ids = torch.zeros((len(rows), width), dtype=torch.int64)
        mask = torch.zeros_like(ids)
        for index, row in enumerate(rows):
            ids[index, :len(row)] = torch.tensor(row)
            mask[index, :len(row)] = 1
        self.calls.append({"texts": list(texts), "input_ids": ids.clone(),
                           "attention_mask": mask.clone(), "max_length": max_length})
        return {"input_ids": ids, "attention_mask": mask}


class DummyEncoder(torch.nn.Module):
    """Aynı token ve konum için aynı çıktıyı verir; Module training durumunu değiştirmez."""

    def __init__(self):
        super().__init__()
        self.states = []

    def forward(self, input_ids, attention_mask):
        self.states.append((self.training, torch.is_grad_enabled()))
        ids = input_ids.to(torch.float32)
        positions = torch.arange(ids.shape[1], device=ids.device).expand_as(ids).float()
        # Pad konumları da sıfır olmayan değer üretir; hatalı pooling gizlenmez.
        hidden = torch.stack((ids + 1, ids.sin(), ids.cos(), positions + 1), dim=-1)
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.fixture(autouse=True)
def offline_and_isolated(monkeypatch):
    # İndirme girişimleri ve tüm socket bağlantıları test hatasıdır.
    local_embeddings._get_cached_embedder.cache_clear()
    forbidden = Mock(side_effect=AssertionError("Bu testte ağ ve model indirmesi yasak."))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(local_embeddings.AutoModel, "from_pretrained", forbidden)
    monkeypatch.setattr(local_embeddings.AutoTokenizer, "from_pretrained", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(evren_adapter, "urlopen", forbidden)
    try:
        yield
    finally:
        local_embeddings._get_cached_embedder.cache_clear()
        forbidden.assert_not_called()


@pytest.fixture
def dummy_embedder():
    model, tokenizer = DummyEncoder(), DummyTokenizer()
    assert model.training is True
    return LocalEmbedder(LocalEmbeddingConfig(batch_size=2, max_length=16),
                         model=model, tokenizer=tokenizer)


def test_config_is_frozen():
    config = LocalEmbeddingConfig()
    assert config.model_name == "intfloat/multilingual-e5-small"
    assert config.query_prefix == "query: " and config.passage_prefix == "passage: "
    with pytest.raises(FrozenInstanceError):
        config.model_name = "changed"


@pytest.mark.parametrize("updates", [
    {"model_name": ""}, {"model_name": "   "},
    {"max_length": 0}, {"max_length": -1},
    {"batch_size": 0}, {"batch_size": -1}, {"device": "mps"},
])
def test_config_rejects_invalid_values(updates):
    with pytest.raises(ValueError):
        LocalEmbeddingConfig(**updates)


@pytest.mark.parametrize("field", ["query_prefix", "passage_prefix"])
@pytest.mark.parametrize("value", [None, 123, b"query: ", [], False])
def test_config_rejects_non_string_prefixes(field, value):
    # Önek türleri model yüklenmeden sözleşmede doğrulanır.
    with pytest.raises(ValueError, match=field):
        LocalEmbeddingConfig(**{field: value})


def test_empty_prefixes_support_models_without_prefixes():
    config = LocalEmbeddingConfig(query_prefix="", passage_prefix="")
    tokenizer = DummyTokenizer()
    embedder = LocalEmbedder(config, model=DummyEncoder(), tokenizer=tokenizer)
    query, passage, plain = (embedder.embed_queries(["x"]), embedder.embed_passages(["x"]),
                             embedder.embed_texts(["x"]))
    assert [item["texts"] for item in tokenizer.calls] == [["x"]] * 3
    assert torch.equal(query, plain) and torch.equal(passage, plain)


@pytest.mark.parametrize("method", ["embed_queries", "embed_passages"])
@pytest.mark.parametrize("text", ["", "   "])
def test_empty_text_is_rejected_before_prefixing(dummy_embedder, method, text):
    with pytest.raises(ValueError):
        getattr(dummy_embedder, method)([text])
    assert dummy_embedder.tokenizer.calls == []
    assert dummy_embedder.model.states == []


@pytest.mark.parametrize("prefix", [None, 123, b"query: ", [], False])
def test_embed_texts_rejects_non_string_prefix(dummy_embedder, prefix):
    with pytest.raises(ValueError, match="prefix"):
        dummy_embedder.embed_texts(["x"], prefix=prefix)
    assert dummy_embedder.tokenizer.calls == []


def test_tokenizer_receives_exact_role_prefixes(dummy_embedder):
    # Genel embed_texts öneksiz kalır; yalnızca role özel çağrılar önek ekler.
    dummy_embedder.embed_queries(["x"])
    dummy_embedder.embed_passages(["x"])
    dummy_embedder.embed_texts(["x"])
    dummy_embedder.embed_texts(["x"], prefix="custom: ")
    assert [item["texts"] for item in dummy_embedder.tokenizer.calls] == [
        ["query: x"], ["passage: x"], ["x"], ["custom: x"],
    ]


@pytest.mark.parametrize("method", ["embed_texts", "embed_queries", "embed_passages"])
def test_module_functions_reject_empty_text_before_loading_model(monkeypatch, method):
    constructor = Mock(side_effect=AssertionError("Boş metinle model yüklenmemeli."))
    monkeypatch.setattr(local_embeddings, "LocalEmbedder", constructor)
    with pytest.raises(ValueError):
        getattr(local_embeddings, method)(["   "])
    constructor.assert_not_called()


def test_module_embed_texts_rejects_invalid_prefix_before_loading_model(monkeypatch):
    constructor = Mock(side_effect=AssertionError("Geçersiz önekle model yüklenmemeli."))
    monkeypatch.setattr(local_embeddings, "LocalEmbedder", constructor)
    with pytest.raises(ValueError, match="prefix"):
        local_embeddings.embed_texts(["x"], prefix=None)
    constructor.assert_not_called()


@pytest.mark.parametrize("texts", ["text", b"text", [], ["   "], [123]])
def test_validate_texts_rejects_invalid_inputs(texts):
    with pytest.raises(ValueError):
        local_embeddings._validate_texts(texts)


def test_validate_texts_accepts_tuple_without_mutation():
    texts = ("Kısa cümle.", "İkinci cümle.")
    result = local_embeddings._validate_texts(texts)
    assert result == list(texts) and isinstance(result, list)


@pytest.mark.parametrize(("value", "count"), [
    ([[1.0, 2.0]], 1), (torch.ones(3), 1), (torch.ones(1, 2, 3), 1),
    (torch.ones(2, 3), 1), (torch.empty(1, 0), 1),
    (torch.ones(1, 3, dtype=torch.float64), 1),
    (torch.ones(1, 3, dtype=torch.int64), 1),
    (torch.tensor([[float("nan"), 1.0]]), 1),
    (torch.tensor([[float("inf"), 1.0]]), 1),
    (torch.tensor([[float("-inf"), 1.0]]), 1),
    (torch.tensor([[1.0, 0.0], [0.0, 0.0]]), 2),
    (torch.ones(1, 2, device="meta"), 1),
])
def test_validate_embeddings_rejects_invalid_tensors(value, count):
    with pytest.raises(ValueError):
        local_embeddings._validate_embeddings(value, count)


def test_validate_embeddings_accepts_valid_tensor():
    local_embeddings._validate_embeddings(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), 2)


def test_mean_pooling_ignores_padding_and_handles_zero_mask():
    # Büyük pad değerleri ortalamaya katılırsa beklenen sonuç bozulur.
    hidden = torch.tensor([[[2.0, 4.0], [4.0, 8.0], [900.0, 900.0]]])
    pooled = LocalEmbedder._mean_pooling(hidden, torch.tensor([[1, 1, 0]]))
    assert torch.allclose(pooled, torch.tensor([[3.0, 6.0]]), atol=1e-6)
    empty = LocalEmbedder._mean_pooling(hidden, torch.zeros(1, 3, dtype=torch.int64))
    assert torch.isfinite(empty).all() and torch.equal(empty, torch.zeros(1, 2))


def test_embeddings_are_independent_of_batch_padding(dummy_embedder):
    short = "Kısa cümle"
    alone = dummy_embedder.embed_texts([short])[0]
    together = dummy_embedder.embed_texts([short, "uzun " * 100])[0]
    first, second = dummy_embedder.tokenizer.calls
    assert first["input_ids"].shape == (1, 4)
    assert second["input_ids"].shape == (2, 16)
    assert second["attention_mask"][0].tolist() == [1] * 4 + [0] * 12
    assert torch.allclose(alone, together, atol=1e-6)


def test_embed_texts_batches_normalizes_and_stays_deterministic(dummy_embedder):
    texts = ["bir", "iki sözcük", "üç farklı sözcük", "dört", "beş son metin"]
    first = dummy_embedder.embed_texts(texts)
    second = dummy_embedder.embed_texts(tuple(texts))
    assert first.shape == (5, 4)
    assert first.dtype == torch.float32 and first.device.type == "cpu"
    assert torch.allclose(first.norm(p=2, dim=1), torch.ones(5), atol=1e-6)
    assert torch.equal(first, second)
    assert [len(item["texts"]) for item in dummy_embedder.tokenizer.calls] == [2, 2, 1] * 2
    assert dummy_embedder.model.training is False
    assert dummy_embedder.model.states == [(False, False)] * 6


def test_get_local_embedder_reuses_equivalent_configs(monkeypatch):
    # Constructor sahtesi gerçek model yüklemeden önbellek yaşam döngüsünü ölçer.
    constructor = Mock(side_effect=lambda config: SimpleNamespace(config=config))
    monkeypatch.setattr(local_embeddings, "LocalEmbedder", constructor)
    first = local_embeddings.get_local_embedder(None)
    assert first is local_embeddings.get_local_embedder(LocalEmbeddingConfig())
    assert constructor.call_args_list == [call(LocalEmbeddingConfig())]
    info = local_embeddings._get_cached_embedder.cache_info()
    assert (info.hits, info.misses, info.currsize, info.maxsize) == (1, 1, 1, 2)
    assert local_embeddings.get_local_embedder(LocalEmbeddingConfig(batch_size=2)) is not first
    info = local_embeddings._get_cached_embedder.cache_info()
    assert (info.hits, info.misses, info.currsize) == (1, 2, 2)
    local_embeddings._get_cached_embedder.cache_clear()
    assert local_embeddings.get_local_embedder() is not first
    assert constructor.call_count == 3


def test_module_embed_texts_uses_cached_embedder(monkeypatch):
    embed = Mock(return_value=torch.ones(1, 4))
    constructor = Mock(return_value=SimpleNamespace(embed_texts=embed))
    monkeypatch.setattr(local_embeddings, "LocalEmbedder", constructor)
    assert local_embeddings.embed_texts(["bir"]) is embed.return_value
    local_embeddings.embed_texts(["iki"], config=LocalEmbeddingConfig())
    local_embeddings.embed_texts(["üç"], prefix="custom: ")
    constructor.assert_called_once_with(LocalEmbeddingConfig())
    assert embed.call_args_list == [call(["bir"], prefix=""), call(["iki"], prefix=""),
                                   call(["üç"], prefix="custom: ")]


def test_module_role_functions_share_model_and_config(monkeypatch, dummy_embedder):
    constructor = Mock(return_value=dummy_embedder)
    monkeypatch.setattr(local_embeddings, "LocalEmbedder", constructor)
    local_embeddings.embed_queries(["x"])
    local_embeddings.embed_passages(["x"], config=LocalEmbeddingConfig())
    constructor.assert_called_once_with(LocalEmbeddingConfig())
    assert [item["texts"] for item in dummy_embedder.tokenizer.calls] == [["query: x"], ["passage: x"]]


def test_custom_prefixes_are_forwarded_and_part_of_cache_key(monkeypatch):
    # Aynı modelin farklı önek ayarları önbellekte birbirine karışmamalı.
    constructor = Mock(side_effect=lambda config: LocalEmbedder(
        config, model=DummyEncoder(), tokenizer=DummyTokenizer(),
    ))
    monkeypatch.setattr(local_embeddings, "LocalEmbedder", constructor)
    config = LocalEmbeddingConfig(query_prefix="soru: ", passage_prefix="kanıt: ")
    local_embeddings.embed_queries(["x"], config=config)
    local_embeddings.embed_passages(["x"], config=config)
    embedder = local_embeddings.get_local_embedder(config)
    assert [item["texts"] for item in embedder.tokenizer.calls] == [["soru: x"], ["kanıt: x"]]
    assert local_embeddings.get_local_embedder() is not embedder
    assert constructor.call_count == 2


def test_resolve_embed_fn_preserves_provider_functions():
    assert pipeline.resolve_embed_fn() is pipeline.embed_texts
    assert pipeline.resolve_embed_fn("evren") is pipeline.embed_texts
    assert pipeline.resolve_embed_fn("local") is local_embeddings.embed_texts
    with pytest.raises(ValueError):
        pipeline.resolve_embed_fn("unknown")


def test_resolve_embed_fns_returns_passage_then_query():
    assert pipeline.resolve_embed_fns() == (pipeline.embed_texts, pipeline.embed_texts)
    assert pipeline.resolve_embed_fns("evren") == (evren_adapter.embed_texts, evren_adapter.embed_texts)
    assert pipeline.resolve_embed_fns("local") == (local_embeddings.embed_passages, local_embeddings.embed_queries)
    with pytest.raises(ValueError):
        pipeline.resolve_embed_fns("unknown")


def pipeline_inputs(provider, *, embedding_model=None):
    # Hash, doğrulanmış kanıt ve config aynı küçük çevrimdışı örnekten üretilir.
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)
    text = "Yerel model kanıtı."
    config = {
        "comparison": {"model": "offline", "settings": {}},
        "retrieval": {"method": "dense", "top_k": 5,
                      "embedding_model": pipeline.resolve_embedding_model(provider)
                      if embedding_model is None else embedding_model},
        "taxonomy_version": "test-v1",
    }
    digest = sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False).encode("utf-8")).hexdigest()
    project = ResearchProject(
        schema_version="0.1", project_id="local-test", version=1, language="tr",
        source_text=text, raw_text_hash=sha256(text.encode("utf-8")).hexdigest(),
        units=[ProjectUnit(id="H01", type="hypothesis", text=text, origin="inferred")],
        status="draft", created_at=now,
    )
    paper = ParsedPaper(
        schema_version="0.1", paper_id="a" * 64, language="tr", page_count=1,
        blocks=[PaperBlock(block_id="p1-b1", page=1, section_path=[], kind="paragraph",
                           text=text, in_references=False, boxes=[])], parser="dummy", warnings=[],
    )
    claims = PaperClaimSet(
        schema_version="0.1", paper_id=paper.paper_id,
        claims=[PaperClaim(
            id="PC01", type="finding", text=text, attribution="own_result", cited_refs=[],
            certainty="asserted", section_role="results",
            evidence=[Evidence(block_id="p1-b1", page=1, section_path=[], quote=text,
                               quote_verified=True, match_type="exact", match_score=1.0)],
        )],
        coverage=ExtractionCoverage(sections_processed=["results"], sections_skipped=[],
                                    blocks_total=1, blocks_considered=1, claims_extracted=1,
                                    claims_dropped_unverified=0),
        run_meta=RunMeta(stage="claim_extraction", model="offline", config_hash=digest,
                         taxonomy_version="test-v1", llm_calls=0, cache_hits=0,
                         input_tokens=0, output_tokens=0, latency_ms=0, started_at=now),
    )
    return (project, paper, claims), config


def run_pipeline(inputs, config, **kwargs):
    response = LLMResponse(text=json.dumps({
        "unit_id": "H01", "relation": "supports", "rationale": "Doğrulanmış örnek.",
        "setting_match": "same", "supporting_claim_ids": ["PC01"],
    }), input_tokens=4, output_tokens=3)
    return pipeline.run_comparison_pipeline(
        *inputs, client=LLMClient(Mock(return_value=response)), model="offline", settings={},
        config_record=config, was_cache_hit=lambda: False, **kwargs,
    )


@pytest.mark.parametrize("provider", ["evren", "local"])
@pytest.mark.parametrize("explicit", [False, True])
def test_pipeline_provider_config_and_explicit_function_priority(
    monkeypatch, dummy_embedder, provider, explicit,
):
    inputs, config = pipeline_inputs(provider)
    before = copy.deepcopy(config)
    embed = Mock(wraps=dummy_embedder.embed_texts)
    if explicit:
        # Açık embed_fn verilince sağlayıcı çözümleyicisi bile çağrılmamalı.
        resolver = Mock(side_effect=AssertionError("embed_fn önceliği ihlal edildi."))
        monkeypatch.setattr(pipeline, "resolve_embed_fn", resolver)
        monkeypatch.setattr(pipeline, "resolve_embed_fns", resolver)
        kwargs = {"embed_fn": embed}
    elif provider == "local":
        # Hem rol sırası hem tokenizer'a ulaşan gerçek önekler doğrulanır.
        passage = Mock(wraps=dummy_embedder.embed_passages)
        query = Mock(wraps=dummy_embedder.embed_queries)
        roles = Mock()
        roles.attach_mock(passage, "passage")
        roles.attach_mock(query, "query")
        monkeypatch.setattr(local_embeddings, "embed_passages", passage)
        monkeypatch.setattr(local_embeddings, "embed_queries", query)
        kwargs = {}
    else:
        monkeypatch.setattr(pipeline, "embed_texts", embed)
        kwargs = {}
    report = run_pipeline(inputs, config, embedding_provider=provider, **kwargs)
    if provider == "local" and not explicit:
        assert roles.mock_calls == [call.passage([inputs[2].claims[0].text]), call.query([inputs[0].units[0].text])]
        assert [item["texts"] for item in dummy_embedder.tokenizer.calls] == [
            ["passage: " + inputs[2].claims[0].text], ["query: " + inputs[0].units[0].text],
        ]
    else:
        assert embed.call_args_list == [call([inputs[2].claims[0].text]), call([inputs[0].units[0].text])]
    assert report.results[0].relation == "supports"
    assert all(meta.config_hash == inputs[2].run_meta.config_hash for meta in report.stage_meta)
    assert config == before
    if provider == "local":
        assert config["retrieval"]["embedding_model"] == LocalEmbeddingConfig().model_name
    if explicit:
        resolver.assert_not_called()


@pytest.mark.parametrize("provider", ["evren", "local"])
@pytest.mark.parametrize("wrong_model", ["other-provider", "invalid-model", "", "sentence-transformers/all-MiniLM-L6-v2"])
def test_pipeline_rejects_wrong_model_before_embedding(provider, wrong_model):
    if wrong_model == "other-provider":
        wrong_model = pipeline.resolve_embedding_model("local" if provider == "evren" else "evren")
    inputs, config = pipeline_inputs(provider, embedding_model=wrong_model)
    embed = Mock(side_effect=AssertionError("Geçersiz config ile embedding çağrıldı."))
    with pytest.raises(ValueError, match="Retrieval"):
        run_pipeline(inputs, config, embedding_provider=provider, embed_fn=embed)
    embed.assert_not_called()


@pytest.mark.parametrize("model_name", [None, "custom/offline-model"])
def test_benchmark_uses_model_override_and_asymmetric_roles(monkeypatch, model_name):
    # Benchmark bağlantısı da gerçek indirme olmadan role özel fonksiyonları kullansın.
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/eval_local_embeddings.py"))
    config_used = []
    tokenizer = DummyTokenizer()

    def get_embedder(config):
        config_used.append(config)
        return LocalEmbedder(config, model=DummyEncoder(), tokenizer=tokenizer)

    monkeypatch.setattr(local_embeddings, "get_local_embedder", get_embedder)
    reference = {"cases": [
        {"id": f"D{i:02}", "kind": "offline", "query": "sorgu", "relevant": [{"claim_id": "PC01"}]}
        for i in range(8)
    ]}
    result = script["evaluate_provider"](
        "local", reference, [SimpleNamespace(id="PC01", text="kanıt")], 2, 16, model_name,
    )
    assert result["model_name"] == (model_name or LocalEmbeddingConfig().model_name)
    assert result["query_prefix"] == "query: " and result["passage_prefix"] == "passage: "
    assert result["local_config"]["model_name"] == result["model_name"]
    assert config_used[0].batch_size == 2 and config_used[0].max_length == 16
    assert [item["texts"] for item in tokenizer.calls] == [["passage: kanıt"]] + [["query: sorgu"]] * 8
    assert result["macro_recall"] == {"3": 1.0, "5": 1.0, "10": 1.0}
