"""Birim karşılaştırmaları ve deterministik rapor sözleşmesi."""

from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .claims import ExtractionCoverage
from .common import (
    ABSENCE_LABELS, DEFAULT_SCOPE_STATEMENT, CoverageLabel, NoveltyLabel,
    OverlapLabel, RunMeta, SecondPass, SettingMatch, Sha256Hex, StanceLabel,
    UtcDatetime, Verification,
)
from .evidence import Evidence


def compute_report_id(
    project_id: str, project_version: int, paper_id: str, config_hash: str
) -> str:
    """Proje sürümü, makale ve pipeline konfigürasyonundan deterministik rapor kimliği üretir."""
    payload = "\x1f".join([project_id, str(project_version), paper_id, config_hash])
    return "rpt_" + sha256(payload.encode("utf-8")).hexdigest()[:12]


class _UnitComparisonBase(BaseModel):
    """Karşılaştırma sonuçlarının ortak kanıt ve doğrulama kurallarını uygular."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    unit_id: str
    rationale: str = Field(min_length=1)
    evidence: list[Evidence]
    verification: Verification
    verification_note: str | None = None
    second_pass: SecondPass
    notes: list[str]

    # Neden: Bölüm 6 R1–R5, kanıt yeterliliğini ve yokluk ile doğrulama durumlarının tutarlılığını zorlar.
    @model_validator(mode="after")
    def validate_comparison(self) -> Self:
        relation = getattr(self, "relation", None)
        absence = relation in ABSENCE_LABELS
        if not absence and not any(item.quote_verified for item in self.evidence):
            raise ValueError("R1: Yokluk dışı sonuçta en az bir doğrulanmış kanıt olmalı.")
        if relation == "mixed" and len(self.evidence) < 2:
            raise ValueError("R2: mixed sonuç en az iki kanıt içermeli.")
        if absence and getattr(self, "setting_match", None) is not None:
            raise ValueError("R3: Yokluk etiketinde setting_match None olmalı.")
        if self.second_pass == "confirmed" and not absence:
            raise ValueError("R4: confirmed second_pass yalnızca yokluk etiketinde kullanılabilir.")
        if self.verification == "disputed" and not self.verification_note:
            raise ValueError("R5: disputed sonucu için dolu verification_note zorunlu.")
        return self


class HypothesisResult(_UnitComparisonBase):
    """Makaledeki kanıtların bir proje hipotezine karşı tutumunu gösterir."""

    unit_type: Literal["hypothesis"]
    relation: StanceLabel
    setting_match: SettingMatch | None = None


class CoverageResult(_UnitComparisonBase):
    """Makalenin bir araştırma sorusunu hangi ölçüde ele aldığını gösterir."""

    unit_type: Literal["research_question"]
    relation: CoverageLabel


class MethodResult(_UnitComparisonBase):
    """Projedeki yöntem veya değerlendirme ile makaledeki yaklaşımın örtüşmesini gösterir."""

    unit_type: Literal["method", "evaluation"]
    relation: OverlapLabel


class ContributionResult(_UnitComparisonBase):
    """Makalenin projenin katkı iddiasını ne ölçüde önceden içerdiğini gösterir."""

    unit_type: Literal["contribution_claim"]
    relation: NoveltyLabel
    setting_match: SettingMatch | None = None


UnitComparison = Annotated[
    HypothesisResult | CoverageResult | MethodResult | ContributionResult,
    Field(discriminator="unit_type"),
]


class ComparisonReport(BaseModel):
    """Bir proje sürümünün tek makaleyle karşılaştırılmasının sonuçlarını ve çalışma kayıtlarını saklar."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    schema_version: Literal["0.1"]
    report_id: str = Field(pattern=r"^rpt_[0-9a-f]{12}$")
    project_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    project_version: int = Field(ge=1)
    paper_id: Sha256Hex
    taxonomy_version: str
    scope_statement: str = Field(default=DEFAULT_SCOPE_STATEMENT, min_length=1)
    results: list[UnitComparison]
    paper_coverage: ExtractionCoverage | None = None
    stage_meta: list[RunMeta] = Field(min_length=1)
    created_at: UtcDatetime

    # Neden: Bölüm 6 ve Karar 3, benzersiz birim ve aşama kayıtlarını, ortak hash'i ve rapor kimliğini doğrular.
    @model_validator(mode="after")
    def validate_report(self) -> Self:
        if len({result.unit_id for result in self.results}) != len(self.results):
            raise ValueError("Sonuçların unit_id değerleri benzersiz olmalı.")
        if len({meta.stage for meta in self.stage_meta}) != len(self.stage_meta):
            raise ValueError("stage_meta içinde her aşama için yalnızca bir kayıt olmalı.")
        config_hash = self.stage_meta[0].config_hash
        if any(meta.config_hash != config_hash for meta in self.stage_meta):
            raise ValueError("Tüm stage_meta kayıtları aynı config_hash değerini taşımalı.")
        expected = compute_report_id(self.project_id, self.project_version, self.paper_id, config_hash)
        if self.report_id != expected:
            raise ValueError("report_id proje, sürüm, makale ve konfigürasyondan hesaplanan değerle eşleşmeli.")
        return self
