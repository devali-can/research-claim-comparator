from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pydantic.dataclasses import dataclass

from .common import Attribution, Certainty, ClaimType


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Response text as returned, with token counts when available."""

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None

# döndürülen yanıt metni ve token sayıları


class ClaimCandidate(BaseModel):
    """An unverified claim and its proposed verbatim source quotation."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    exact_quote: Annotated[str, StringConstraints(strip_whitespace=False)] = Field(
        min_length=1, max_length=1200, pattern=r"\S"
    )
    claim: str = Field(min_length=1, max_length=500)
    type: ClaimType
    attribution: Attribution
    certainty: Certainty


class ClaimExtractorOutput(BaseModel):
    """The candidate list returned for a single paper block."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    claims: list[ClaimCandidate]
