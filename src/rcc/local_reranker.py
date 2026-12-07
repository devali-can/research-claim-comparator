"""CPU üzerinde isteğe bağlı sorgu–pasaj cross-encoder puanlaması."""

import math
from collections.abc import Mapping, MutableMapping, Sequence
from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Eski modül importları aynı sözleşme nesnesini kullanmaya devam eder.
from rcc.contracts.local_reranker import LocalRerankerConfig, RankedClaims, ScorePairsFn


def _validate_query_and_passages(query: str, passages: Sequence[str]) -> list[str]:
    # Sorgu ve pasajları önek eklemeden, özgün metinleri koruyarak doğrula.
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query boş olmayan bir str olmalıdır.")
    if not isinstance(passages, Sequence) or isinstance(passages, (str, bytes)):
        raise ValueError("passages bir Sequence[str] olmalıdır.")
    clean_passages = list(passages)
    if not clean_passages:
        raise ValueError("passages boş olamaz.")
    if any(not isinstance(text, str) or not text.strip() for text in clean_passages):
        raise ValueError("Her passage boş olmayan bir str olmalıdır.")
    return clean_passages


class LocalReranker:
    def __init__(self, config: LocalRerankerConfig | None = None, *, tokenizer=None, model=None):
        self.config = LocalRerankerConfig() if config is None else config
        self.device = torch.device(self.config.device)
        # Testler hazır nesne verebilir; import sırasında hiçbir model yüklenmez.
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(self.config.model_name)
        self.model = model if model is not None else AutoModelForSequenceClassification.from_pretrained(self.config.model_name)
        self.model.to(self.device)
        self.model.eval()

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        """Boş olmayan ham sorgu ve pasajlar için giriş sırasıyla list[float] döndürür.

        Geçersiz girdiler tokenizasyondan önce ValueError üretmelidir. Puanlama
        batch halinde, eval ve inference modunda CPU üzerinde yapılmalıdır.
        Her çiftin [batch, 1] çıktısından sonlu bir float32 logit beklenir;
        pasaj sayısı ve metinler korunur, önek eklenmez, gradient oluşmaz.
        """
        # crosse encoderın forward pass'i
        # sorgu ve pasaj birlikte tek bir girdi olacak ve logit verecek
        clean_passages = _validate_query_and_passages(query=query, passages=passages)
        scores: list[float] = []
        with torch.inference_mode(): #encoderda da inference kullandık no_grads değil , gradyan grafiği direkt oluşmucak
            # Bellek kullanımını ve metin uzunluğunu config ile sınırla.
            for start in range(0, len(clean_passages), self.config.batch_size):
                batch = clean_passages[start:start + self.config.batch_size]
                forward_inputs = self.tokenizer(
                    [query] * len(batch), batch, padding=True, truncation=True,
                    max_length=self.config.max_length, return_tensors="pt",
                )
                forward_inputs = {k: v.to(self.device) for k, v in forward_inputs.items()}
                logits = self.model(**forward_inputs).logits
                if not isinstance(logits, torch.Tensor) or logits.shape != (len(batch), 1):
                    raise ValueError("Reranker logits şekli [batch, 1] olmalıdır.")

                # [batch,1] > [batch]
                # Son batch tek elemanlı olsa da vektör boyutunu koru.
                values = logits.reshape(-1).to(device="cpu", dtype=torch.float32)
                #Sonlu mu? NaN/inf sıralamayı sessizce bozar.
                if not torch.isfinite(values).all().item():
                    raise ValueError("Reranker sonlu ve pasaj sayısı kadar skor üretmelidir.")
                scores.extend(values.tolist())
        return scores


            




@lru_cache(maxsize=2)
def _get_cached_reranker(config: LocalRerankerConfig) -> LocalReranker:
    # Aynı frozen config için modeli yalnızca bir kez yükle.
    return LocalReranker(config)


def get_local_reranker(config: LocalRerankerConfig | None = None) -> LocalReranker:
    return _get_cached_reranker(LocalRerankerConfig() if config is None else config)


def score_pairs(query: str, passages: Sequence[str], *, config: LocalRerankerConfig | None = None) -> list[float]:
    # Geçersiz girdiler model yüklenmesine yol açmasın.
    clean_passages = _validate_query_and_passages(query, passages)
    return get_local_reranker(config).score_pairs(query, clean_passages)


def rerank_candidates(
    query: str, ranked_claims: RankedClaims, claim_texts_by_id: Mapping[str, str],
    *, top_k: int, score_fn: ScorePairsFn | None = None,
    scores_out: MutableMapping[str, float] | None = None,
) -> list[tuple[str, float]]:
    """(docstring aynen kalsın)"""
    # 1) top_k doğrulaması (bool, int'in alt sınıfı olduğu için ayrıca elenir)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k negatif olmayan bir tam sayı olmalıdır.")

    # 2) Erken dönüş: puanlama yok, model yükleme yok, girdi sızdırılmaz
    if top_k == 0 or not ranked_claims:
        return list(ranked_claims)

    # 3) Puanlanacak aday sayısı ve kimlikleri
    count = min(top_k, len(ranked_claims))
    claim_ids = [claim_id for claim_id, _ in ranked_claims[:count]]

    # 4) Ham metinleri giriş sırasıyla topla
    passages = []
    for claim_id in claim_ids:
        text = claim_texts_by_id.get(claim_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Boş olmayan metin bulunamadı: {claim_id}")
        passages.append(text)

    # 5) Skorlayıcıyı seç ve çağır
    scorer = score_fn if score_fn is not None else score_pairs
    scores = list(scorer(query, passages))

    # 6) Skor sayısı kontrolü
    if len(scores) != len(passages):
        raise ValueError("Reranker skor sayısı puanlanan aday sayısına eşit olmalıdır.")

    # 7) Sıralama (sonluluk ve tür doğrulamasını rerank_claims yapar, TAM liste verilir)
    reranked = rerank_claims(ranked_claims=ranked_claims, scores=scores)

    # 8) scores_out'a yalnızca başarılı yolda yaz
    if scores_out is not None:
        scores_out.update(zip(claim_ids, scores))

    return reranked


def rerank_claims(
    ranked_claims: Sequence[tuple[str, float]], scores: Sequence[float],
) -> list[tuple[str, float]]:
    """İlk len(scores) adayı yeniden sıralar; özgün dense skorları ve kuyruğu korur."""
    if len(scores) > len(ranked_claims):
        raise ValueError("Reranker skor sayısı aday sayısını aşamaz.")
    if any(isinstance(score, bool) or not isinstance(score, (int, float))
           or not math.isfinite(score) for score in scores):
        raise ValueError("Reranker skorları sonlu sayılar olmalıdır.")
    # Kararlı sıralama eşit logitlerde ilk aşamanın sırasını korur.
    head = sorted(zip(ranked_claims[:len(scores)], scores), key=lambda item: -item[1])
    return [pair for pair, _ in head] + list(ranked_claims[len(scores):])
