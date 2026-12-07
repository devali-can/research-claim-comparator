"""Controlled-vector smoke test; no embedding or comparator calls."""

import socket

import pytest
import torch

from rcc import evren_adapter
from rcc.bm25 import build_bm25_index, rank_bm25
from rcc.hybrid import rank_hybrid, reciprocal_rank_fusion
from rcc.retrieval import rank_claims


def test_rank_hybrid_combines_both_contributions_without_api(monkeypatch):
    def forbid_network(*args, **kwargs):
        pytest.fail("Network and embedding calls are forbidden in this smoke test")

    monkeypatch.setattr(evren_adapter, "urlopen", forbid_network)
    monkeypatch.setattr(evren_adapter, "embed_texts", forbid_network)
    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    monkeypatch.setattr(socket, "create_connection", forbid_network)

    claim_ids = ["PC01", "PC02", "PC03"]
    claim_texts = ["semantic match", "BM25", "BM25 detailed explanation"]
    query_embedding = torch.tensor([[1.0, 0.0]])
    claim_embeddings = torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])
    index = build_bm25_index(claim_texts)

    dense = rank_claims(query_embedding, claim_embeddings, claim_ids, top_k=2)
    lexical = rank_bm25("BM25", index, claim_ids, top_k=2)
    assert [claim_id for claim_id, _ in dense] == ["PC01", "PC02"]
    assert [claim_id for claim_id, _ in lexical] == ["PC02", "PC03"]

    result = rank_hybrid(
        "BM25", query_embedding, claim_embeddings, index, claim_ids,
        candidate_k=2, top_k=1,
    )

    assert len(result) == 1
    assert result[0][0] == "PC02"
    assert result[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert result[0][1] > 1 / 61


def test_rank_hybrid_uses_dense_order_when_bm25_is_empty(monkeypatch):
    def forbid_network(*args, **kwargs):
        pytest.fail("Unexpected network request")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    monkeypatch.setattr(evren_adapter, "urlopen", forbid_network)
    claim_ids = ["PC01", "PC02", "PC03"]
    index = build_bm25_index(["alpha", "beta", "gamma"])
    query_embedding = torch.tensor([[1.0, 0.0]])
    claim_embeddings = torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])
    assert rank_bm25("unseen", index, claim_ids, top_k=2) == []
    result = rank_hybrid(
        "unseen", query_embedding, claim_embeddings, index, claim_ids,
        candidate_k=2, top_k=2,
    )
    assert [claim_id for claim_id, _ in result] == ["PC01", "PC02"]
    assert [score for _, score in result] == pytest.approx([1 / 61, 1 / 62])


def test_rrf_shared_candidate_receives_both_contributions():
    result = reciprocal_rank_fusion([["A", "B"], ["B", "C"]])
    assert result[0][0] == "B"
    assert dict(result)["B"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_first_rank_uses_one_based_definition():
    assert reciprocal_rank_fusion([["A"]])[0][1] == pytest.approx(1 / 61)


def test_rank_hybrid_empty_corpus_returns_no_matches(monkeypatch):
    def forbid_ranker(*args, **kwargs):
        pytest.fail("Empty claim pool must return before calling either ranker")

    monkeypatch.setattr("rcc.hybrid.rank_claims", forbid_ranker)
    monkeypatch.setattr("rcc.hybrid.rank_bm25", forbid_ranker)
    assert rank_hybrid(
        "query", torch.tensor([[1.0, 0.0]]), torch.empty((0, 2)),
        build_bm25_index([]), [], candidate_k=2, top_k=1,
    ) == []
