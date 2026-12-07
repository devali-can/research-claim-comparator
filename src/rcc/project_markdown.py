"""Etiketli Markdown paragraflarından iki birimli taslak proje oluşturur."""

import re

from rcc.contracts.common import Language, SourceSpan
from rcc.contracts.project import ProjectUnit, ResearchProject
from rcc.project_builder import build_project
from rcc.text_utils import normalize_text


def parse_project_markdown(
    source_text: str, *, project_id: str, language: Language
) -> ResearchProject:
    """Boş satırlarla ayrılan Hipotez: ve Katkı iddiası: paragraflarını okur."""
    source = normalize_text(source_text)
    paragraphs = list(re.finditer(r"^(?![ \t]*$).+(?:\n(?![ \t]*$).+)*", source, re.MULTILINE))
    units = []
    for label, unit_id, unit_type in (
        ("Hipotez:", "H01", "hypothesis"),
        ("Katkı iddiası:", "C01", "contribution_claim"),
    ):
        matches = [p for p in paragraphs if source.startswith(label, p.start())]
        if not matches:
            raise ValueError(f"{label} etiketi eksik.")
        if len(matches) > 1:
            raise ValueError(f"{label} etiketi yinelenmiş.")

        paragraph = matches[0]
        body_start = paragraph.start() + len(label)
        body = source[body_start:paragraph.end()]
        text = body.strip()
        if not text:
            raise ValueError(f"{label} ifadesi boş.")
        start = body_start + len(body) - len(body.lstrip())
        units.append(ProjectUnit(
            id=unit_id, type=unit_type, text=text, origin="explicit",
            span=SourceSpan(start=start, end=start + len(text)),
        ))

    return build_project(source, units, project_id=project_id, language=language)
