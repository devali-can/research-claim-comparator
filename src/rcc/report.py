"""Doğrulanmış rapor ve proje kayıtlarını dosya erişimi olmadan Markdown'a dönüştürür."""

import re

from rcc.contracts.comparison import ComparisonReport
from rcc.contracts.project import ResearchProject


def _text_block(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def render_markdown(report: ComparisonReport, project: ResearchProject) -> str:
    """Birim metinlerini eşleşen proje sürümünden alır; kayıtlı kararları aynen sunar."""
    if (report.project_id, report.project_version) != (project.project_id, project.version):
        raise ValueError("Report and project must have the same project ID and version")
    units = {unit.id: unit for unit in project.units}
    for result in report.results:
        if result.unit_id not in units:
            raise ValueError(f"Project unit not found: {result.unit_id}")
        if units[result.unit_id].type != result.unit_type:
            raise ValueError(f"Project unit type does not match report: {result.unit_id}")

    parts = [
        "# Karşılaştırma raporu",
        f"Rapor: `{report.report_id}`",
        f"Proje: `{report.project_id}` — sürüm {report.project_version}",
        f"Makale: `{report.paper_id}`",
        "## Kayıtlı değerlendirme kapsamı",
        _text_block(report.scope_statement),
    ]
    for result in report.results:
        parts.extend([
            f"## {result.unit_id} ({result.unit_type})",
            "### Birim metni",
            _text_block(units[result.unit_id].text),
            "### Model kararı",
            f"Model etiketi: `{result.relation}`",
        ])
        setting = getattr(result, "setting_match", None)
        if setting is not None:
            parts.append(f"setting_match: `{setting}`")
        parts.extend(["AI yorumu (kayıtlı gerekçe):", _text_block(result.rationale), "### Kanıtlar"])
        if not result.evidence:
            parts.append("Kayıtta kanıt bulunmuyor.")
        for number, evidence in enumerate(result.evidence, start=1):
            claim_id = evidence.claim_id if evidence.claim_id is not None else "belirtilmemiş"
            parts.extend([
                f"#### Kanıt {number}",
                f"Claim ID: {claim_id} — Sayfa: {evidence.page} — Blok: {evidence.block_id}",
                _text_block(evidence.quote),
            ])
        parts.extend([
            "### Kayıtlı inceleme",
            f"Doğrulama durumu: `{result.verification}`",
            f"İkinci geçiş: `{result.second_pass}`",
        ])
        if result.verification_note is not None:
            parts.extend(["İnceleme notu:", _text_block(result.verification_note)])
        if result.notes:
            parts.append("### Kayıtlı notlar")
            parts.extend(_text_block(note) for note in result.notes)
    return "\n\n".join(parts) + "\n"
