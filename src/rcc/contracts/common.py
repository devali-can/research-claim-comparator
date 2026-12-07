"""Sözleşmelerin ortak türleri ve çalışma kayıtları."""

from datetime import datetime, timezone
from typing import Annotated, Literal, Self
from unicodedata import is_normalized

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

Language = Literal["tr", "en", "other"]
UnitType = Literal["research_question", "hypothesis", "method", "contribution_claim", "evaluation", "scope"]
ProjectStatus = Literal["draft", "approved"]
Origin = Literal["explicit", "inferred", "user_edited"]
BlockKind = Literal["paragraph", "table", "figure_caption", "equation", "list"]
ClaimType = Literal["research_question", "method", "finding", "contribution", "limitation", "background"]
Attribution = Literal["own_result", "cited_prior_work", "background", "unclear"]
Certainty = Literal["asserted", "hedged", "speculative"]
SectionRole = Literal["abstract", "introduction", "method", "results", "discussion", "conclusion", "other"]
MatchType = Literal["exact", "fuzzy", "none"]
SettingMatch = Literal["same", "different", "unclear"]
Verification = Literal["not_run", "agrees", "disputed", "insufficient"]
SecondPass = Literal["not_run", "confirmed", "revised"]
CoordOrigin = Literal["bottom_left", "top_left"]
StanceLabel = Literal["supports", "contradicts", "mixed", "not_addressed"]
CoverageLabel = Literal["directly_addressed", "partially_addressed", "not_addressed"]
OverlapLabel = Literal["same", "partial_overlap", "different", "not_addressed"]
NoveltyLabel = Literal["anticipated", "partially_anticipated", "not_anticipated"]

ABSENCE_LABELS = frozenset({"not_addressed", "not_anticipated"})
DEFAULT_SCOPE_STATEMENT = (
    "Bu değerlendirme yalnızca incelenen makaleye göre yapılmıştır; "
    "araştırmanın genel özgünlüğü hakkında hüküm içermez."
)


# Neden: Bölüm 1 ve Karar 1, normalizasyonu değiştirmeden doğrulamayı gerektirir.
def _validate_normalized_text(value: str) -> str:
    if "\r" in value or not is_normalized("NFC", value):
        raise ValueError("Metin NFC olmalı ve CR karakteri içermemeli.")
    return value


# Neden: Bölüm 1 ve Karar 2, naive zamanı reddedip aware zamanı UTC'ye taşır.
def _validate_utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Zaman timezone-aware olmalı.")
    return value.astimezone(timezone.utc)


NormalizedText = Annotated[
    str, StringConstraints(strip_whitespace=False), AfterValidator(_validate_normalized_text)
]
UtcDatetime = Annotated[datetime, AfterValidator(_validate_utc_datetime)]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class SourceSpan(BaseModel):
    """Projenin ham metnindeki bir parçayı Python karakter ofsetleriyle gösterir."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    start: int = Field(ge=0)
    end: int

    # Neden: Bölüm 2 SourceSpan, aralığın pozitif uzunlukta olmasını gerektirir.
    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.end <= self.start:
            raise ValueError("end, start değerinden büyük olmalı.")
        return self


class RunMeta(BaseModel):
    """Bir pipeline aşamasının yapılandırmasını, zamanını ve kaynak kullanımını kaydeder."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    stage: Literal["project_parse", "claim_extraction", "comparison", "verification", "second_pass", "report"]
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    taxonomy_version: str | None = None
    config_hash: Sha256Hex
    pipeline_config: Literal["A", "B", "C"] | None = None
    llm_calls: int = Field(ge=0)
    cache_hits: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    latency_ms: int = Field(ge=0)
    started_at: UtcDatetime

    # Neden: Bölüm 2 RunMeta, önbellek sayısını ve deterministik aşamanın çağrı sayısını sınırlar.
    @model_validator(mode="after")
    def validate_call_counts(self) -> Self:
        if self.cache_hits > self.llm_calls:
            raise ValueError("cache_hits, llm_calls değerini aşamaz.")
        if self.model is None and self.llm_calls != 0:
            raise ValueError("model None olduğunda llm_calls sıfır olmalı.")
        return self
