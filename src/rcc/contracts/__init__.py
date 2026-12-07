"""Araştırma karşılaştırma sözleşmelerinin herkese açık arayüzü."""

from .claims import Conditions, ExtractionCoverage, PaperClaim, PaperClaimSet, SkippedSection
from .common import (
    ABSENCE_LABELS, DEFAULT_SCOPE_STATEMENT, Attribution, BlockKind, Certainty,
    ClaimType, CoordOrigin, CoverageLabel, Language, MatchType, NormalizedText,
    NoveltyLabel, Origin, OverlapLabel, ProjectStatus, RunMeta, SecondPass,
    SectionRole, SettingMatch, Sha256Hex, SourceSpan, StanceLabel, UnitType,
    UtcDatetime, Verification,
)
from .comparison import (
    ComparisonReport, ContributionResult, CoverageResult, HypothesisResult,
    MethodResult, UnitComparison, compute_report_id,
)
from .evidence import Evidence
# Ayarlar model bağımlılıkları olmadan dışarı açılır.
from .local_reranker import LocalRerankerConfig, RerankFn
from .paper import BBox, PaperBlock, ParsedPaper
from .project import ProjectParseResult, ProjectUnit, ResearchProject

__all__ = [
    "ABSENCE_LABELS", "DEFAULT_SCOPE_STATEMENT", "Attribution", "BBox", "BlockKind",
    "Certainty", "ClaimType", "ComparisonReport", "Conditions", "ContributionResult",
    "CoordOrigin", "CoverageLabel", "CoverageResult", "Evidence", "ExtractionCoverage",
    "HypothesisResult", "Language", "MatchType", "MethodResult", "NormalizedText",
    "NoveltyLabel", "Origin", "OverlapLabel", "PaperBlock", "PaperClaim", "PaperClaimSet",
    "ParsedPaper", "ProjectParseResult", "ProjectStatus", "ProjectUnit", "ResearchProject",
    "RunMeta", "SecondPass", "SectionRole", "SettingMatch", "Sha256Hex", "SkippedSection",
    "SourceSpan", "StanceLabel", "UnitComparison", "UnitType", "UtcDatetime",
    "Verification", "compute_report_id", "LocalRerankerConfig", "RerankFn",
]
