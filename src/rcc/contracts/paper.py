"""Ayrıştırılmış makale ve sayfa konumu sözleşmeleri."""

from re import fullmatch
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .common import BlockKind, CoordOrigin, Language, NormalizedText, Sha256Hex


class BBox(BaseModel):
    """Makaledeki bir alanın sayfa koordinatlarını ve koordinat sistemini saklar."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    page: int = Field(ge=1)
    x0: float
    y0: float
    x1: float
    y1: float
    page_width: float = Field(gt=0)
    page_height: float = Field(gt=0)
    coord_origin: CoordOrigin

    # Neden: Bölüm 4 BBox, dikdörtgenin iki eksende de pozitif uzunlukta olmasını gerektirir.
    @model_validator(mode="after")
    def validate_rectangle(self) -> Self:
        if not self.x0 < self.x1 or not self.y0 < self.y1:
            raise ValueError("x0 < x1 ve y0 < y1 olmalı.")
        return self


class PaperBlock(BaseModel):
    """Makaleden çıkarılmış metni, bölüm yolunu ve sayfa konumlarını saklar."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    block_id: str
    page: int = Field(ge=1)
    section_path: list[str]
    kind: BlockKind
    text: NormalizedText
    in_references: bool
    boxes: list[BBox]

    # Neden: Bölüm 4 ve Karar 1, boş blok metnini reddederken ham boşlukları korur.
    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Blok metni boş olamaz.")
        return value

    # Neden: Bölüm 1 ve 4, blok kimliğinde pozitif sayfa ve sıra numarası ile page tutarlılığını gerektirir.
    @model_validator(mode="after")
    def validate_block_id(self) -> Self:
        match = fullmatch(r"p([1-9][0-9]*)-b([1-9][0-9]*)", self.block_id)
        if match is None or int(match[1]) != self.page:
            raise ValueError("block_id p{page}-b{n} biçiminde olmalı ve page ile eşleşmeli.")
        return self


class ParsedPaper(BaseModel):
    """PDF kimliği ve ayrıştırıcı bilgisiyle birlikte makalenin metin bloklarını saklar."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    schema_version: Literal["0.1"]
    paper_id: Sha256Hex
    title: str | None = None
    abstract: str | None = None
    language: Language
    page_count: int = Field(ge=1)
    blocks: list[PaperBlock] = Field(min_length=1)
    parser: str
    warnings: list[str]

    # Neden: Bölüm 4 ParsedPaper, blok kimliklerinin belge içinde benzersiz olmasını gerektirir.
    @model_validator(mode="after")
    def validate_block_ids(self) -> Self:
        if len({block.block_id for block in self.blocks}) != len(self.blocks):
            raise ValueError("block_id değerleri benzersiz olmalı.")
        return self
