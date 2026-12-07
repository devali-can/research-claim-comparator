"""BM25 için ortak metin hazırlama arayüzü."""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import log


@dataclass
class BM25Index:
    term_counts: list[Counter[str]]
    claim_lengths: list[int]
    average_length: float
    idf: dict[str, float]


def tokenize_for_bm25(text: str) -> list[str]:
    """ProjectUnit.text ve PaperClaim.text için kaynak metni değiştirmeden token üretir."""
    return [token.casefold() for token in re.findall(r"\w+(?:[-@.]\w+)*", text)]
# recall@10 bge-4.5 gibi ifadeler farklı tokenlere ayrılmasın
# hem sorguya hem claime aynı tokenize işleme kurllarını uygulamalıyız

def build_bm25_index(claim_texts: Sequence[str]) -> BM25Index:
    """Claim sırasını koruyarak BM25 için terim ve uzunluk istatistiklerini kurar."""
    term_counts: list[Counter[str]] = []
    claim_lengths: list[int] = []
    document_frequencies: Counter[str] = Counter()
    for claim in claim_texts:
        tokens = tokenize_for_bm25(claim)
        token_counts = Counter(tokens) # tokenlerin claim içindeki sayısı
        term_counts.append(token_counts) # claim içindeki tokenlerin sayısı
        claim_lengths.append(len(tokens))# claimin uzunluğu
        document_frequencies.update(token_counts.keys()) # tokenin frekansı

    claim_count = len(term_counts)
    average_length = sum(claim_lengths) / claim_count if claim_count else 0.0
    idf = {
        term: log(1 + (claim_count - df + 0.5) / (df + 0.5))
        for term, df in document_frequencies.items() # burası klasik idf formülü
    }
    return BM25Index(
        term_counts=term_counts,
        claim_lengths=claim_lengths,
        average_length=average_length,
        idf=idf,
    )

def score_bm25(
    query: str,
    index: BM25Index,
    *,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[float]:
    """Sorgunun BM25 skorlarını claim sırasını koruyarak hesaplar."""
    if index.average_length == 0:
        return [0.0] * len(index.term_counts)

    query_terms = dict.fromkeys(tokenize_for_bm25(query))
    scores: list[float] = []
    for token_counts, doc_len in zip(index.term_counts, index.claim_lengths):
        score = 0.0
        length_factor = k1 * (1 - b + b * doc_len / index.average_length)
        for term in query_terms:
            tf = token_counts[term]
            if tf == 0:
                continue
            score += index.idf[term] * tf * (k1 + 1) / (tf + length_factor)
        scores.append(score)
    return scores


def rank_bm25(
    query: str,
    index: BM25Index,
    claim_ids: Sequence[str],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    """Pozitif BM25 eşleşmelerini azalan skorla, eşitlikte girdi sırasıyla döndürür."""
    scores = score_bm25(query, index)
    if len(scores) != len(claim_ids):
        raise ValueError("Number of claim IDs must match the number of BM25 scores")
    if type(top_k) is not int or not 1 <= top_k <= len(scores):
        raise ValueError("top_k must be an integer between 1 and the number of claims")

    matches = [
        (claim_id, score)
        for claim_id, score in zip(claim_ids, scores)
        if score > 0.0
    ]
    matches.sort(key=lambda match: match[1], reverse=True)
    return matches[:top_k]
