import io
import json
from unittest.mock import Mock

import pytest
import torch

from rcc import evren_adapter
from rcc.retrieval import rank_claims


@pytest.fixture(autouse=True)
def local_http(monkeypatch):
    """Keep every test offline, including unexpected calls."""
    monkeypatch.setenv("EVREN_API_KEY", "test-placeholder")
    mock = Mock(side_effect=AssertionError("Unexpected HTTP request"))
    monkeypatch.setattr(evren_adapter, "urlopen", mock)
    return mock


def json_response(payload):
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


def test_embeddings_preserve_claim_identity_when_response_is_reversed(local_http):
    local_http.side_effect = [
        json_response({"data": [{"index": 0, "embedding": [1, 0]}]}),
        json_response({"data": [
            {"index": 1, "embedding": [0, 1]},
            {"index": 0, "embedding": [1, 0]},
        ]}),
    ]

    query = evren_adapter.embed_texts(["Güneş enerjisi"])
    claims = evren_adapter.embed_texts(["Güneş elektrik üretir.", "Yağış arttı."])

    assert query.shape == (1, 2)
    assert claims.shape == (2, 2)
    assert query.dtype == claims.dtype == torch.float32
    assert rank_claims(query, claims, ["claim-A", "claim-B"]) == [
        ("claim-A", 1.0), ("claim-B", 0.0),
    ]
    request = local_http.call_args.args[0]
    assert request.full_url == evren_adapter._EMBEDDINGS_URL
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert request.has_header("X-api-key")
    assert json.loads(request.data) == {
        "model": "qwen3-embedding-8b",
        "input": ["Güneş elektrik üretir.", "Yağış arttı."],
    }
    assert local_http.call_args.kwargs == {"timeout": 600.0}


@pytest.mark.parametrize("texts", [[], "single string", [""], ["  "], [None]])
def test_invalid_inputs_fail_before_http(texts, local_http):
    with pytest.raises(ValueError):
        evren_adapter.embed_texts(texts)
    local_http.assert_not_called()


def test_missing_key_fails_before_http(monkeypatch, local_http):
    monkeypatch.delenv("EVREN_API_KEY")
    with pytest.raises(ValueError, match="EVREN_API_KEY"):
        evren_adapter.embed_texts(["claim"])
    local_http.assert_not_called()


@pytest.mark.parametrize("payload", [
    {},
    {"data": None},
    {"data": []},
    {"data": [None, None]},
    {"data": [{"index": True}, {"index": 1}]},
    {"data": [{"index": 0}, {"index": 0}]},
    {"data": [{"index": 0}, {"index": 2}]},
    {"data": [{"index": 0}, {"index": 1}]},
    {"data": [{"index": 0, "embedding": []}, {"index": 1, "embedding": []}]},
    {"data": [{"index": 0, "embedding": [1]}, {"index": 1, "embedding": [1, 2]}]},
    {"data": [{"index": 0, "embedding": ["1"]}, {"index": 1, "embedding": [2]}]},
    {"data": [{"index": 0, "embedding": [True]}, {"index": 1, "embedding": [2]}]},
    {"data": [{"index": 0, "embedding": [float("nan")]}, {"index": 1, "embedding": [2]}]},
    {"data": [{"index": 0, "embedding": [float("inf")]}, {"index": 1, "embedding": [2]}]},
    {"data": [{"index": 0, "embedding": [1e100]}, {"index": 1, "embedding": [2]}]},
])
def test_invalid_embedding_response_is_rejected(payload, local_http):
    local_http.side_effect = None
    local_http.return_value = json_response(payload)
    with pytest.raises(ValueError):
        evren_adapter.embed_texts(["claim A", "claim B"])


def test_chat_response_still_uses_chat_endpoint(local_http):
    local_http.side_effect = None
    local_http.return_value = json_response({
        "choices": [{"message": {"content": "answer"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    })
    response = evren_adapter.EvrenGenerateCall(timeout=12)(
        [{"role": "user", "content": "question"}], model="chat-model", settings={},
    )
    assert response.text == "answer"
    assert (response.input_tokens, response.output_tokens) == (3, 1)
    request = local_http.call_args.args[0]
    assert request.full_url == evren_adapter._CHAT_COMPLETIONS_URL
    assert local_http.call_args.kwargs == {"timeout": 12}


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k_is_rejected(top_k):
    with pytest.raises(ValueError, match="positive integer"):
        rank_claims(torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]), ["A"], top_k=top_k)


def test_empty_claims_return_no_matches():
    assert rank_claims(torch.tensor([[1.0, 0.0]]), torch.empty((0, 2)), []) == []
