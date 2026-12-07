from hashlib import sha256
from unicodedata import normalize

import pytest

from rcc.project_markdown import parse_project_markdown


HYPOTHESIS = "Yeniden sıralama\nkanıt bulmayı iyileştirir."
CONTRIBUTION = "İki aşamalı bir yöntem\nöneriyoruz."
SOURCE = (
    "\n# Çok adımlı arama\n\n"
    "Yöntem: İlk 20 parçayı getiriyoruz.\n\n"
    f"Hipotez:  {HYPOTHESIS}  \n \t\n"
    f"Katkı iddiası:\t{CONTRIBUTION}\n"
)


@pytest.mark.parametrize("source", [SOURCE, normalize("NFD", SOURCE).replace("\n", "\r\n")],
                         ids=["multiline", "crlf-and-nfd"])
def test_project_preserves_normalized_source_and_exact_spans(source):
    project = parse_project_markdown(source, project_id="arama-projesi", language="tr")

    assert project.source_text == SOURCE
    assert project.raw_text_hash == sha256(SOURCE.encode("utf-8")).hexdigest()
    assert (project.project_id, project.language) == ("arama-projesi", "tr")
    assert project.status == "draft" and project.approved_at is None
    assert len(project.units) == 2
    for unit, (unit_id, unit_type, text) in zip(project.units, [
        ("H01", "hypothesis", HYPOTHESIS), ("C01", "contribution_claim", CONTRIBUTION),
    ], strict=True):
        assert (unit.id, unit.type, unit.origin, unit.text) == (unit_id, unit_type, "explicit", text)
        start = SOURCE.index(text)
        assert (unit.span.start, unit.span.end) == (start, start + len(text))
        assert project.source_text[unit.span.start:unit.span.end] == unit.text


def test_spans_follow_labels_when_statements_repeat_and_contribution_comes_first():
    source = "Yöntem: Aynı ifade.\nHipotez: Paragraf içi örnek.\n\nKatkı iddiası: Aynı ifade.\n\nHipotez: Aynı ifade."
    project = parse_project_markdown(source, project_id="ornegi-sec", language="tr")
    hypothesis, contribution = project.units
    assert hypothesis.id == "H01" and contribution.id == "C01"
    assert hypothesis.text == contribution.text == "Aynı ifade."
    assert hypothesis.span.start == source.index("Hipotez: Aynı ifade.") + len("Hipotez: ")
    assert contribution.span.start == source.index("Katkı iddiası: ") + len("Katkı iddiası: ")


@pytest.mark.parametrize(("label", "other"), [
    ("Hipotez:", "Katkı iddiası:"), ("Katkı iddiası:", "Hipotez:"),
])
@pytest.mark.parametrize(("paragraphs", "error"), [
    (["Açıklama içinde {label} geçiyor."], "eksik"),
    (["{label}  \t"], "boş"),
    (["{label} İlk ifade.", "{label} İkinci ifade."], "yinelenmiş"),
])
def test_label_errors_name_the_field(label, other, paragraphs, error):
    source = "\n\n".join([p.format(label=label) for p in paragraphs] + [f"{other} Geçerli ifade."])
    with pytest.raises(ValueError, match=f"{label}.*{error}"):
        parse_project_markdown(source, project_id="ornek-proje", language="tr")
