from collections.abc import Sequence

from torch import Tensor

from rcc.bm25 import BM25Index, rank_bm25
from rcc.retrieval import rank_claims

# Her claim’in listelerdeki sıra katkılarını topla ve toplam puana göre sırala
def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    rank_constant: int = 60,
) -> list[tuple[str, float]]:

    scores: dict[str, float] = {}
    
    for ranking in rankings:
        for rank, claim_id in enumerate(ranking, start=1):
            contribution = 1 / (rank_constant + rank)
            scores[claim_id] = scores.get(claim_id, 0.0) + contribution

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)

	# İki listenin ID sırasını RRF’ye ver ve birleştirmeden sonra ilk top_k adayı seç.
def bm25_dense_to_rrf(
        dense_ranked: list[tuple[str, float]],
        bm25_ranked: list[tuple[str, float]],
        *,
        top_k: int = 5,
)-> list[tuple[str, float]]:
    
    dense_ids = [claim_id for claim_id, _ in dense_ranked]
    bm25_ids = [claim_id for claim_id, _ in bm25_ranked]

    rrf_ranked = reciprocal_rank_fusion([dense_ids, bm25_ids])
    selected = rrf_ranked[:top_k]
    return selected

	# Aynı claim kümesinde dense ve BM25 adaylarını seç, sonra iki sıralamayı birleştir.
def rank_hybrid(
        query: str,
        query_embedding: Tensor,
        claim_embeddings: Tensor,
        bm25_index: BM25Index,
        claim_ids: Sequence[str],
        *,
        candidate_k: int = 20,
        top_k: int = 5,
) -> list[tuple[str, float]]:

    if not claim_ids:
        return []

    pool_k = min(candidate_k, len(claim_ids))

    ranked_claims = rank_claims(query_embedding, claim_embeddings, claim_ids, top_k=pool_k)
    bm25_ranked = rank_bm25(query, bm25_index, claim_ids, top_k = pool_k)

    fused_ranked = bm25_dense_to_rrf(ranked_claims, bm25_ranked, top_k=top_k)
    return fused_ranked
