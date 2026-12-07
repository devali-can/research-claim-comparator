"""Makaleden alınan alıntıların doğrulama sözleşmesi."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .common import Attribution, MatchType, NormalizedText


class Evidence(BaseModel):
    """Bir makale alıntısını, kaynak konumunu ve metin eşleşmesinin sonucunu taşır."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    block_id: str
    page: int
    section_path: list[str]
    quote: NormalizedText
    quote_verified: bool
    match_type: MatchType
    match_score: float | None = Field(default=None, ge=0, le=1)
    quote_start: int | None = None
    quote_end: int | None = None
    claim_id: str | None = None
    attribution: Attribution | None = None

    # Neden: Bölüm 5 ve Karar 1, alıntıyı normalizasyon kontrolünden sonra genel metin kuralıyla strip eder.
    @field_validator("quote")
    @classmethod
    def validate_quote(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > 1200:
            raise ValueError("quote 1 ile 1200 karakter arasında olmalı.")
        return value

    # Neden: Bölüm 5 ve Karar 5, doğrulama bayrağı, eşleşme skoru ve çift ofsetin tutarlı olmasını gerektirir.
    @model_validator(mode="after")
    def validate_match(self) -> Self:
        if self.quote_verified != (self.match_type != "none"):
            raise ValueError("quote_verified, match_type ile tutarlı olmalı.")
        if self.match_type == "exact" and self.match_score != 1.0:
            raise ValueError("exact eşleşme için match_score 1.0 olmalı.")
        if self.match_type == "fuzzy":
            if self.match_score is None or not 0 < self.match_score < 1:
                raise ValueError("fuzzy eşleşme için 0 < match_score < 1 olmalı.")
        if self.match_type == "none" and self.match_score is not None and self.match_score >= 1:
            raise ValueError("none eşleşmede match_score 1 olamaz.")
        if (self.quote_start is None) != (self.quote_end is None):
            raise ValueError("quote_start ve quote_end birlikte verilmelidir.")
        if self.quote_start is not None and self.quote_end is not None:
            if self.quote_start >= self.quote_end:
                raise ValueError("quote_start, quote_end değerinden küçük olmalı.")
            if self.match_type == "none":
                raise ValueError("none eşleşmede alıntı ofsetleri None olmalı.")
        return self
