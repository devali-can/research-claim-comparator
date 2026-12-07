"""Araştırma projesi ve proje ayrıştırma sözleşmeleri."""

from hashlib import sha256
from re import fullmatch
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .common import (
    Language, NormalizedText, Origin, ProjectStatus, RunMeta, Sha256Hex,
    SourceSpan, UnitType, UtcDatetime,
)


class ProjectUnit(BaseModel):
    """Araştırma fikrinden çıkarılan tek bir karşılaştırılabilir birimi saklar."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    id: str
    type: UnitType
    text: str = Field(min_length=1, max_length=1000)
    span: SourceSpan | None = None
    origin: Origin

    # Neden: Bölüm 1 ve 3, kimlik önekinin türle uyumunu ve açık birimin kaynak aralığını zorunlu kılar.
    @model_validator(mode="after")
    def validate_identity_and_origin(self) -> Self:
        prefixes = {
            "research_question": "RQ", "hypothesis": "H", "method": "M",
            "contribution_claim": "C", "evaluation": "EV", "scope": "SC",
        }
        if fullmatch(prefixes[self.type] + r"[0-9]{2,}", self.id) is None:
            raise ValueError("Birim kimliği, tür öneki ve en az iki rakam içermeli.")
        if self.origin == "explicit" and self.span is None:
            raise ValueError("explicit birim için span zorunlu.")
        return self


class ResearchProject(BaseModel):
    """Ham araştırma metnini ve onaylanabilir proje sürümünü birlikte saklar."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    schema_version: Literal["0.1"]
    project_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    version: int = Field(ge=1)
    language: Language
    title: str | None = None
    problem: str | None = None
    source_text: NormalizedText
    raw_text_hash: Sha256Hex
    units: list[ProjectUnit]
    status: ProjectStatus
    created_at: UtcDatetime
    approved_at: UtcDatetime | None = None

    # Neden: Bölüm 3 ve Karar 1, boş ham metni reddederken baş ve son boşlukları korur.
    @field_validator("source_text")
    @classmethod
    def validate_source_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source_text boş olamaz.")
        return value

    # Neden: Bölüm 3 ve Karar 1, kimlikleri, ham metin hash'ini, açık aralıkları ve onay durumunu doğrular.
    @model_validator(mode="after")
    def validate_project(self) -> Self:
        if len({unit.id for unit in self.units}) != len(self.units):
            raise ValueError("Birim kimlikleri benzersiz olmalı.")
        if self.raw_text_hash != sha256(self.source_text.encode("utf-8")).hexdigest():
            raise ValueError("raw_text_hash saklanan source_text ile eşleşmeli.")
        for unit in self.units:
            if unit.origin == "explicit" and unit.span is not None:
                if unit.span.end > len(self.source_text):
                    raise ValueError("explicit birimin span aralığı source_text içinde olmalı.")
        if self.status == "approved":
            if self.approved_at is None:
                raise ValueError("approved proje için approved_at zorunlu.")
            if not any(unit.type != "scope" for unit in self.units):
                raise ValueError("approved projede en az bir scope olmayan birim olmalı.")
        elif self.approved_at is not None:
            raise ValueError("draft proje için approved_at None olmalı.")
        return self


class ProjectParseResult(BaseModel):
    """Proje ayrıştırıcısının taslak projesini, uyarılarını ve çalışma kaydını taşır."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    project: ResearchProject
    warnings: list[str]
    run_meta: RunMeta

    # Neden: Bölüm 3 ProjectParseResult yalnızca taslak proje ve project_parse kaydı döndürür.
    @model_validator(mode="after")
    def validate_parse_result(self) -> Self:
        if self.project.status != "draft":
            raise ValueError("Ayrıştırma sonucu draft proje içermeli.")
        if self.run_meta.stage != "project_parse":
            raise ValueError("run_meta.stage project_parse olmalı.")
        return self
