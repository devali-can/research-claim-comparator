from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class LocalEmbbed:

    """yerel gömülü embedding nesnesi için veri sözleşmesi"""
    # hugging facede kullanılcak encoder modelinin adı
    # Çok dilli sorgu ve claim'ler için E5 omurgasını varsayılan kullan.
    model_name : str = "intfloat/multilingual-e5-small"

    # kelime sayısı şuana kadar maks 48 çıktı 128den fazla bir claim gelirse sessizce gerisi atılır!
    max_length : int = 128

    batch_size : int = 32

    device: str = "cpu" # rank_claims ile uyumlu

    # Yeni alanları sona ekleyerek eski konumsal config çağrılarını koru.
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "

    def __post_init__(self) -> None:
        # Fail-fast doğrulama: Hatalı ayarlarla model yüklemeye çalışmadan anında dur
        if not self.model_name or not self.model_name.strip():
            raise ValueError("model_name boş olamaz.")
        if self.max_length <= 0:
            raise ValueError("max_length pozitif bir tam sayı olmalıdır.")
        if self.batch_size <= 0:
            raise ValueError("batch_size pozitif bir tam sayı olmalıdır.")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device yalnızca 'cpu' veya 'cuda' olabilir.")
        # Boş önek geçerlidir; önek kullanmayan modeller de çalışabilsin.
        for name in ("query_prefix", "passage_prefix"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} bir str olmalıdır.")


