from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import socket

import pytest

from rcc.contracts.common import RunMeta
from rcc.contracts.comparison import (
    ComparisonReport,
    ContributionResult,
    CoverageResult,
    HypothesisResult,
    MethodResult,
    compute_report_id,
)
from rcc.contracts.evidence import Evidence
from rcc.contracts.project import ProjectUnit, ResearchProject
from rcc.report import render_markdown


@pytest.fixture
def make_records():
    def make(results, *, project_id="renderer-example", project_version=1, units=None):
        now = datetime(2026, 12, 6, tzinfo=timezone.utc)
        if units is None:
            units = [
                ProjectUnit(id=result.unit_id, type=result.unit_type,
                            text=f"{result.unit_id}: İlgili kanıt karşılaştırılır.", origin="inferred")
                for result in results
            ]
        source = "\n".join(unit.text for unit in units)
        project = ResearchProject(
            schema_version="0.1", project_id=project_id, version=project_version,
            language="tr", source_text=source, raw_text_hash=sha256(source.encode()).hexdigest(),
            units=units, status="draft", created_at=now,
        )
        paper_id, config_hash = "a" * 64, "b" * 64
        report = ComparisonReport(
            schema_version="0.1",
            report_id=compute_report_id("renderer-example", 1, paper_id, config_hash),
            project_id="renderer-example", project_version=1, paper_id=paper_id,
            taxonomy_version="0.1", results=results, created_at=now,
            stage_meta=[RunMeta(
                stage="comparison", model=None, config_hash=config_hash,
                llm_calls=0, cache_hits=0, input_tokens=0, output_tokens=0,
                latency_ms=0, started_at=now,
            )],
        )
        return report, project
    return make


def evidence(quote="Kaynak bulgusu.", claim_id="PC01"):
    return Evidence(
        block_id="p7-b1", page=7, section_path=["Results"], quote=quote,
        claim_id=claim_id, quote_verified=True, match_type="exact", match_score=1.0,
        quote_start=0, quote_end=len(quote),
    )


def test_preserves_model_decision_quotes_sources_and_separate_review(make_records):
    quote = "| Model | Hits@10 |\n| X | 0.75 |\n\n  İkinci satır: `değer` ve ``` işareti."
    result = HypothesisResult(
        unit_id="H01", unit_type="hypothesis", relation="supports", setting_match="unclear",
        rationale="Modelin özgün gerekçesi.\nKoşul eşitliği belirsizdir.",
        evidence=[evidence(quote), evidence("Claim kimliği olmayan özgün alıntı.", None)],
        verification="disputed", verification_note="İnceleme: supports kararı kaynakla uyuşmuyor.",
        second_pass="not_run", notes=["Aday ID'leri: PC01, PC02.", "Kayıtlı ek not."],
    )
    report, project = make_records([result])
    before_report, before_project = report.model_dump(), project.model_dump()

    markdown = render_markdown(report, project)

    assert "Model etiketi: `supports`" in markdown
    assert "setting_match: `unclear`" in markdown
    assert project.units[0].text in markdown and result.rationale in markdown
    assert f"````text\n{quote}\n````" in markdown
    assert "Claim ID: PC01 — Sayfa: 7 — Blok: p7-b1" in markdown
    assert "Claim ID: belirtilmemiş — Sayfa: 7 — Blok: p7-b1" in markdown
    assert report.scope_statement in markdown
    review = markdown.split("### Kayıtlı inceleme", 1)[1]
    decision = markdown.split("### Model kararı", 1)[1].split("### Kanıtlar", 1)[0]
    assert result.verification_note in review and result.verification_note not in decision
    assert "Doğrulama durumu: `disputed`" in review
    assert markdown.index(result.notes[0]) < markdown.index(result.notes[1])
    assert report.model_dump() == before_report and project.model_dump() == before_project


@pytest.mark.parametrize(("result_type", "unit_id", "unit_type", "label"), [
    (HypothesisResult, "H01", "hypothesis", "not_addressed"),
    (ContributionResult, "C01", "contribution_claim", "not_anticipated"),
    (CoverageResult, "RQ01", "research_question", "not_addressed"),
    (MethodResult, "M01", "method", "not_addressed"),
])
def test_empty_evidence_keeps_recorded_label_and_candidate_scope(
    make_records, result_type, unit_id, unit_type, label,
):
    rationale = "Verilen 5 aday claim ile sınırlı ön değerlendirme: bu adaylarda dayanak bulunmadı."
    result = result_type(
        unit_id=unit_id, unit_type=unit_type, relation=label, rationale=rationale,
        evidence=[], verification="not_run", second_pass="not_run",
        notes=["Makale geneline ilişkin yokluk doğrulanmadı.", "Aday ID'leri: PC01, PC02, PC03, PC04, PC05."],
    )
    report, project = make_records([result])

    markdown = render_markdown(report, project)

    assert f"Model etiketi: `{label}`" in markdown
    assert rationale in markdown and all(note in markdown for note in result.notes)
    assert "Kayıtta kanıt bulunmuyor." in markdown
    assert "İkinci geçiş: `not_run`" in markdown
    assert "setting_match:" not in markdown
    assert "Makale bu konuyu ele almıyor." not in markdown


@pytest.mark.parametrize(("result_type", "unit_id", "unit_type", "label"), [
    (CoverageResult, "RQ01", "research_question", "directly_addressed"),
    (MethodResult, "M01", "method", "same"),
    (MethodResult, "EV01", "evaluation", "partial_overlap"),
])
def test_result_families_without_setting_match(make_records, result_type, unit_id, unit_type, label):
    result = result_type(
        unit_id=unit_id, unit_type=unit_type, relation=label, rationale="Kayıtlı AI yorumu.",
        evidence=[evidence()], verification="agrees", second_pass="not_run", notes=[],
    )
    report, project = make_records([result])
    markdown = render_markdown(report, project)
    assert f"Model etiketi: `{label}`" in markdown
    assert "setting_match:" not in markdown
    assert "İnceleme notu:" not in markdown


@pytest.mark.parametrize("mismatch", ["project_id", "project_version", "missing_unit", "unit_type"])
def test_rejects_unrelated_project_context(make_records, mismatch):
    result = HypothesisResult(
        unit_id="H01", unit_type="hypothesis", relation="supports", rationale="Gerekçe.",
        evidence=[evidence()], verification="not_run", second_pass="not_run", notes=[],
    )
    options = {}
    if mismatch == "project_id":
        options["project_id"] = "other-project"
    elif mismatch == "project_version":
        options["project_version"] = 2
    elif mismatch == "missing_unit":
        options["units"] = [ProjectUnit(id="H02", type="hypothesis", text="Diğer birim.", origin="inferred")]
    else:
        result = CoverageResult(
            unit_id="H01", unit_type="research_question", relation="not_addressed",
            rationale="Kayıtlı kapsam.", evidence=[], verification="not_run", second_pass="not_run", notes=[],
        )
        options["units"] = [ProjectUnit(id="H01", type="hypothesis", text="Hipotez.", origin="inferred")]
    report, project = make_records([result], **options)
    with pytest.raises(ValueError):
        render_markdown(report, project)


def test_rendering_has_no_file_or_network_access(make_records, monkeypatch):
    result = HypothesisResult(
        unit_id="H01", unit_type="hypothesis", relation="not_addressed", rationale="Adaylarla sınırlıdır.",
        evidence=[], verification="not_run", second_pass="not_run", notes=[],
    )
    report, project = make_records([result])

    def forbidden(*args, **kwargs):
        pytest.fail("Renderer must not access files or network")

    with monkeypatch.context() as patch:
        patch.setattr("builtins.open", forbidden)
        patch.setattr(Path, "open", forbidden)
        patch.setattr(socket, "create_connection", forbidden)
        patch.setattr(socket.socket, "connect", forbidden)
        assert isinstance(render_markdown(report, project), str)
