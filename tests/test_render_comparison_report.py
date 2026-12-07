import json
import runpy
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pytest

from rcc.contracts.common import RunMeta
from rcc.contracts.comparison import ComparisonReport, HypothesisResult, compute_report_id
from rcc.contracts.evidence import Evidence
from rcc.contracts.project import ProjectUnit, ResearchProject
from rcc.report import render_markdown


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/render_comparison_report.py"


@pytest.fixture
def inputs(tmp_path):
    now = datetime(2026, 12, 6, tzinfo=timezone.utc)
    text = "Türkçe örnek hipotez."
    project = ResearchProject(
        schema_version="0.1", project_id="cli-example", version=1, language="tr",
        source_text=text, raw_text_hash=sha256(text.encode()).hexdigest(),
        units=[ProjectUnit(id="H01", type="hypothesis", text=text, origin="inferred")],
        status="draft", created_at=now,
    )
    paper_id, config_hash = "a" * 64, "b" * 64
    quote = "İlk satır.\nİkinci satır: Hits@10."
    report = ComparisonReport(
        schema_version="0.1", report_id=compute_report_id(project.project_id, 1, paper_id, config_hash),
        project_id=project.project_id, project_version=1, paper_id=paper_id,
        taxonomy_version="0.1", created_at=now,
        results=[HypothesisResult(
            unit_id="H01", unit_type="hypothesis", relation="supports", setting_match="unclear",
            rationale="API'siz betik kontrolü için sabit örnek.",
            evidence=[Evidence(
                block_id="p2-b1", page=2, section_path=[], quote=quote, claim_id="PC01",
                quote_verified=True, match_type="exact", match_score=1.0,
            )],
            verification="not_run", second_pass="not_run", notes=[],
        )],
        stage_meta=[RunMeta(
            stage="comparison", model=None, config_hash=config_hash, llm_calls=0,
            cache_hits=0, input_tokens=0, output_tokens=0, latency_ms=0, started_at=now,
        )],
    )
    report_path, project_path = tmp_path / "report.json", tmp_path / "project.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    project_path.write_text(project.model_dump_json(indent=2), encoding="utf-8")
    return report_path, project_path


@pytest.fixture
def cli():
    return runpy.run_path(str(SCRIPT))["main"]


def arguments(inputs, output):
    return ["--report", str(inputs[0]), "--project", str(inputs[1]), "--output", str(output)]


def test_valid_cli_produces_utf8_markdown(inputs, tmp_path):
    output = tmp_path / "nested" / "report.md"
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(SCRIPT), *arguments(inputs, output)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    report = ComparisonReport.model_validate_json(inputs[0].read_text(encoding="utf-8"))
    project = ResearchProject.model_validate_json(inputs[1].read_text(encoding="utf-8"))
    assert output.read_text(encoding="utf-8") == render_markdown(report, project)
    assert output.as_posix() in result.stdout.replace("\\", "/")
    assert b"\r\n" not in output.read_bytes()


@pytest.mark.parametrize("existing_output", [False, True])
@pytest.mark.parametrize("problem", [
    "report_json", "project_json", "report_schema", "project_schema",
    "project_id", "version", "missing_unit",
])
def test_invalid_inputs_never_create_or_modify_output(cli, inputs, tmp_path, capsys, existing_output, problem):
    output = tmp_path / "report.md"
    original = b"Existing report must remain unchanged.\n"
    if existing_output:
        output.write_bytes(original)
    if problem.endswith("_json"):
        inputs[0 if problem == "report_json" else 1].write_text("{invalid", encoding="utf-8")
    elif problem == "report_schema":
        value = json.loads(inputs[0].read_text(encoding="utf-8"))
        value["report_id"] = "rpt_000000000000"
        inputs[0].write_text(json.dumps(value), encoding="utf-8")
    else:
        value = json.loads(inputs[1].read_text(encoding="utf-8"))
        if problem == "project_schema":
            value["raw_text_hash"] = "c" * 64
        elif problem == "project_id":
            value["project_id"] = "different-project"
        elif problem == "version":
            value["version"] = 2
        elif problem == "missing_unit":
            value["units"] = []
        inputs[1].write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    assert cli(arguments(inputs, output)) != 0
    assert "Hata:" in capsys.readouterr().err
    assert output.read_bytes() == original if existing_output else not output.exists()


@pytest.mark.parametrize("source_number", [0, 1])
def test_output_cannot_overwrite_either_input(cli, inputs, capsys, source_number):
    before = [path.read_bytes() for path in inputs]
    assert cli(arguments(inputs, inputs[source_number])) != 0
    assert "üzerine yazamaz" in capsys.readouterr().err
    assert [path.read_bytes() for path in inputs] == before


def test_output_cannot_overwrite_input_through_hard_link(cli, inputs, tmp_path):
    output = tmp_path / "alias.md"
    try:
        output.hardlink_to(inputs[0])
    except OSError as exc:
        pytest.skip(f"Hard links unavailable: {exc}")
    original = inputs[0].read_bytes()
    assert cli(arguments(inputs, output)) != 0
    assert inputs[0].read_bytes() == output.read_bytes() == original


def test_render_error_preserves_existing_output(cli, inputs, tmp_path, monkeypatch, capsys):
    output = tmp_path / "report.md"
    output.write_bytes(b"Keep this report")

    def fail_render(*args):
        raise ValueError("Örnek render hatası")

    monkeypatch.setitem(cli.__globals__, "render_markdown", fail_render)
    assert cli(arguments(inputs, output)) != 0
    assert "Örnek render hatası" in capsys.readouterr().err
    assert output.read_bytes() == b"Keep this report"


def test_write_failure_preserves_existing_output_and_cleans_temporary_file(cli, inputs, tmp_path, monkeypatch):
    output = tmp_path / "report.md"
    output.write_bytes(b"Keep this report")

    def fail_replace(*args):
        raise OSError("Output cannot be replaced")

    monkeypatch.setattr(Path, "replace", fail_replace)
    assert cli(arguments(inputs, output)) != 0
    assert output.read_bytes() == b"Keep this report"
    assert list(tmp_path.glob(".report.md.*.tmp")) == []
