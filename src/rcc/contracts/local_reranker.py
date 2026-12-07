"""Yerel reranker ayarları ve ortak çağrı sözleşmeleri."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LocalRerankerConfig:
    """CPU üzerinde cross-encoder puanlamasının değişmez ayarları."""

    model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    device: str = "cpu"
    max_length: int = 512
    batch_size: int = 16

    def __post_init__(self) -> None:
        # Hatalı ayarlarla model indirmeden veya yüklemeden dur.
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name boş olmayan bir str olmalıdır.")
        if self.device != "cpu":
            raise ValueError("Reranker device yalnızca 'cpu' olabilir.")
        for name in ("max_length", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} pozitif bir tam sayı olmalıdır.")


# Dense skorlar sıralama değişse de aday kimlikleriyle birlikte korunur.
RankedClaims = Sequence[tuple[str, float]]
ScorePairsFn = Callable[[str, Sequence[str]], list[float]]


class RerankFn(Protocol):
    """Pipeline ve test enjeksiyonunun aynı aday sıralama arayüzü."""

    def __call__(
        self, query: str, ranked_claims: RankedClaims,
        claim_texts_by_id: Mapping[str, str], *, top_k: int,
    ) -> list[tuple[str, float]]:
        """Sorguya göre yalnızca ilk K adayı yeniden sıralanmış olarak döndürür."""
        ...
