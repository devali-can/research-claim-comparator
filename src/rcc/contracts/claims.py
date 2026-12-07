"""Makale iddiaları ve iddia çıkarım kapsamının sözleşmeleri."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import Attribution, Certainty, ClaimType, RunMeta, SectionRole, Sha256Hex
from .evidence import Evidence


class Conditions(BaseModel):
    """Bir bulgunun elde edildiği veri, model ve deney koşullarını saklar."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    domain_or_dataset: str | None = None
    model_or_scale: str | None = None
    setting_notes: str | None = None


class PaperClaim(BaseModel):
    """Makaleden çıkarılmış tek bir iddiayı doğrulanmış alıntılarla birlikte saklar."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    id: str = Field(pattern=r"^PC\d{2,}$")
    type: ClaimType
    text: str = Field(max_length=500)
    evidence: list[Evidence] = Field(min_length=1)
    attribution: Attribution
    cited_refs: list[str]
    certainty: Certainty
    conditions: Conditions | None = None
    section_role: SectionRole

    # Neden: Bölüm 5 PaperClaim, tüm kanıt alıntılarının doğrulanmış olmasını gerektirir.
    @model_validator(mode="after")
    def validate_evidence(self) -> Self:
        if not all(item.quote_verified for item in self.evidence):
            raise ValueError("Claim kanıtlarının tümü quote_verified=True olmalı.")
        return self


class SkippedSection(BaseModel):
    """İddia çıkarımı sırasında atlanan bir bölümün adını ve gerekçesini kaydeder."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    section: str
    reason: str


class ExtractionCoverage(BaseModel):
    """İddia çıkarımının taradığı bölümleri ve blok ile iddia sayılarını kaydeder."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    sections_processed: list[str]
    sections_skipped: list[SkippedSection]
    blocks_total: int = Field(ge=0)
    blocks_considered: int = Field(ge=0)
    claims_extracted: int
    claims_dropped_unverified: int

    # Neden: Bölüm 5 ExtractionCoverage, taranan blok sayısının toplamı aşmasını engeller.
    @model_validator(mode="after")
    def validate_block_counts(self) -> Self:
        if self.blocks_considered > self.blocks_total:
            raise ValueError("blocks_considered, blocks_total değerini aşamaz.")
        return self


class PaperClaimSet(BaseModel):
    """Bir makalenin iddialarını çıkarım kapsamı ve çalışma kaydıyla birlikte saklar."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    schema_version: Literal["0.1"]
    paper_id: Sha256Hex
    claims: list[PaperClaim]
    coverage: ExtractionCoverage
    run_meta: RunMeta

    # Neden: Bölüm 5 PaperClaimSet, benzersiz kimlikleri, tutulan iddia sayısını ve çıkarım aşamasını doğrular.
    @model_validator(mode="after")
    def validate_claim_set(self) -> Self:
        if len({claim.id for claim in self.claims}) != len(self.claims):
            raise ValueError("Claim kimlikleri benzersiz olmalı.")
        if self.coverage.claims_extracted != len(self.claims):
            raise ValueError("claims_extracted, claims uzunluğuyla eşleşmeli.")
        if self.run_meta.stage != "claim_extraction":
            raise ValueError("run_meta.stage claim_extraction olmalı.")
        return self
