
from pydantic.dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Response text as returned, with token counts when available."""

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None

# döndürülen yanıt metni ve token sayıları
