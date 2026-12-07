from rcc.contracts.local_embeddings import LocalEmbbed as LocalEmbeddingConfig

import torch
from collections.abc import Sequence
# Aynı ayarlar için yüklenen modeli yeniden kullan.
from functools import lru_cache
from transformers import AutoModel, AutoTokenizer
import torch.nn.functional as F

def _validate_texts(texts: Sequence[str]) -> list[str]:
    """metinlerin geçerliliğinin kontrolü"""
    if not isinstance(texts, (Sequence)) or isinstance(texts, (str, bytes)):
        raise ValueError("texts bir sequence olmalıdır.")
        
    texts_list = list(texts)
    if not texts_list:
        raise ValueError("texts boş olamaz.")
        
    for i, text in enumerate(texts_list):
        if not isinstance(text, str):
            raise ValueError(f"Metin {i} bir string olmalıdır.")
        if not text.strip():
            raise ValueError(f"Metin {i} boş olamaz.")
    return texts_list

def _validate_embeddings(embeddings: torch.Tensor, expected_count: int) -> None:
    """embeddinglerin geçerliliğinin kontrolü"""
    if not isinstance(embeddings, torch.Tensor):
        raise ValueError("embeddings bir torch.Tensor olmalıdır.")
    # [N, D]
    if embeddings.ndim != 2:
        raise ValueError("embeddings 2 boyutlu bir tensor olmalıdır.")
    if embeddings.size(0) != expected_count:
        raise ValueError(f"embeddings satır sayısı {expected_count} olmalıdır, ancak {embeddings.size(0)} bulundu.")

    if not embeddings.shape[1] > 0 :
        raise ValueError("embeddings boyutu 0'den büyük olmalıdır.")

    if embeddings.dtype is not torch.float32:
        raise ValueError("embeddings dtype'i torch.float32 olmalıdır.")

    if embeddings.device.type != "cpu":
        raise ValueError("embeddings yalnızca CPU üzerinde olmalıdır.")
    
    if torch.isfinite(embeddings).all().item() is False:
        raise ValueError("embeddings içinde sonsuz veya NaN değerler bulunmamalıdır.")

    embeddings_norm = torch.linalg.vector_norm(embeddings, ord=2, dim=1)
     # tüm embeddinglerin normu 0'dan büyük olmalı
    if not torch.all(embeddings_norm > 0):
        raise ValueError("embeddings içinde normu 0 olan vektörler bulunmamalıdır.")

class LocalEmbedder:
    def __init__(self, config: LocalEmbeddingConfig | None = None, * , model= None , tokenizer= None) -> None:
        self.config = LocalEmbeddingConfig() if config is None else config
        self.model = model if model is not None else AutoModel.from_pretrained(self.config.model_name)
        self.device = torch.device(self.config.device)
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(self.config.model_name)
        self.model.to(self.device)
        self.model.eval() # Değerlendirme modu ile çağır

    @staticmethod
    def _mean_pooling(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """mean pooling ile embeddingleri hesapla"""

        attention_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)

        summed = (token_embeddings * attention_mask).sum(dim=1)

        counts = attention_mask.sum(dim=1).clamp(min=1e-9) # sıfıra bölme hatası

        return summed / counts

    def embed_texts(self, texts: Sequence[str], *, prefix: str = "") -> torch.Tensor:

        # Boş metinler önekle geçerli hale gelmeden önce doğrulansın.
        clean_texts = _validate_texts(texts)
        if not isinstance(prefix, str):
            raise ValueError("prefix bir str olmalıdır.")
        if prefix:
            clean_texts = [f"{prefix}{text}" for text in clean_texts]

        # batch çıktılarının birekeceği liste
        batch_embeddings: list[torch.Tensor] = []

        with torch.inference_mode():
            for i in range(0, len(clean_texts), self.config.batch_size):
                batch = clean_texts[i: i + self.config.batch_size] # o anki batch dilimi

                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_length,
                    return_tensors="pt"
                )
                # dict comprehension: dummy tokenizer düz dict döndürse de çalışır
                encoded = {k: v.to(self.device) for k, v in encoded.items()}

                outputs = self.model(**encoded)

                pooled = self._mean_pooling(
                    outputs.last_hidden_state, encoded["attention_mask"] 
                )

                normalized = F.normalize(pooled, p=2, dim=-1)

                batch_embeddings.append(
                    normalized.to(device="cpu", dtype= torch.float32)
                )
        # [B1,D], [B2,D], . . . . , -> [N,D]
        embeddings = torch.cat(batch_embeddings, dim=0)

        _validate_embeddings(embeddings, expected_count=len(clean_texts))

        return embeddings

    # E5 sorgu ve pasaj rollerini aynı pooling ve normalizasyon yoluna bağla.
    def embed_queries(self, texts: Sequence[str]) -> torch.Tensor:
        return self.embed_texts(texts, prefix=self.config.query_prefix)

    def embed_passages(self, texts: Sequence[str]) -> torch.Tensor:
        return self.embed_texts(texts, prefix=self.config.passage_prefix)


# Bellekte en fazla iki farklı konfigürasyonun modelini tut.
@lru_cache(maxsize=2)
def _get_cached_embedder(config: LocalEmbeddingConfig) -> LocalEmbedder:
    # Modeli yalnızca önbellekte bulunmayan ilk istekte yükle.
    return LocalEmbedder(config)


def get_local_embedder(config: LocalEmbeddingConfig | None = None) -> LocalEmbedder:
    # None ve açık varsayılan ayar aynı önbellek anahtarını kullansın.
    resolved_config = LocalEmbeddingConfig() if config is None else config
    return _get_cached_embedder(resolved_config)


def embed_texts(
    texts: Sequence[str], *, config: LocalEmbeddingConfig | None = None, prefix: str = ""
) -> torch.Tensor:
    # Evren ile aynı çağrı biçimini koruyarak yerel modele yönlendir.
    # Hatalı girdiler model yüklemesine yol açmadan reddedilsin.
    clean_texts = _validate_texts(texts)
    if not isinstance(prefix, str):
        raise ValueError("prefix bir str olmalıdır.")
    return get_local_embedder(config).embed_texts(clean_texts, prefix=prefix)


def embed_queries(
    texts: Sequence[str], *, config: LocalEmbeddingConfig | None = None
) -> torch.Tensor:
    # Aynı önbellekli modeli sorgu önekiyle kullan.
    clean_texts = _validate_texts(texts)
    return get_local_embedder(config).embed_queries(clean_texts)


def embed_passages(
    texts: Sequence[str], *, config: LocalEmbeddingConfig | None = None
) -> torch.Tensor:
    # Aynı önbellekli modeli pasaj önekiyle kullan.
    clean_texts = _validate_texts(texts)
    return get_local_embedder(config).embed_passages(clean_texts)




