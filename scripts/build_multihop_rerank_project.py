"""Tam Markdown kaynağından iki birimli taslak üretir ve JSON'u doğrular."""

import json
from hashlib import sha256
from pathlib import Path

from rcc.contracts.common import SourceSpan
from rcc.contracts.project import ProjectUnit, ResearchProject
from rcc.project_builder import build_project
from rcc.text_utils import normalize_text


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "examples" / "multihop-rerank-project.md"
OUTPUT = ROOT / "artifacts" / "multihop-rerank-example"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> None:
    # Başlık, amaç, yöntem, boşluklar ve satırlar korunur; yalnızca mevcut
    # text_utils normalizasyonu (NFC/LF) uygulanır. Ofsetler aynı metni kullanır.
    input_bytes = INPUT.read_bytes()
    file_text = input_bytes.decode("utf-8")
    source_text = normalize_text(file_text)
    paragraphs = source_text.split("\n\n")

    specifications = (
        ("H01", "hypothesis", "Hipotez: "),
        ("C01", "contribution_claim", "Katkı iddiası: "),
    )
    selected = []
    units = []
    for unit_id, unit_type, prefix in specifications:
        matches = [paragraph for paragraph in paragraphs if paragraph.startswith(prefix)]
        require(len(matches) == 1, "İstenen paragraf dosyada tam bir kez bulunmalı.")
        # Dosya sonundaki satır sonu birim ifadesine dahil değildir;
        # paragraf içindeki satır sonları aynen kalır.
        paragraph = matches[0].rstrip("\n")
        selected.append(paragraph)
        text = paragraph[len(prefix):]
        require(source_text.count(text) == 1, "Birim metni kaynakta benzersiz olmalı.")
        start = source_text.index(text)
        units.append(ProjectUnit(
            id=unit_id,
            type=unit_type,
            text=text,
            span=SourceSpan(start=start, end=start + len(text)),
            origin="explicit",
        ))

    project = build_project(
        source_text,
        units,
        project_id="multihop-rerank-example",
        language="tr",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    project_path = OUTPUT / "project.json"
    with project_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(project.model_dump_json(indent=2) + "\n")

    loaded = ResearchProject.model_validate_json(project_path.read_text(encoding="utf-8"))
    require(loaded == project, "JSON gidiş-dönüşü nesneyi korumalı.")
    require(loaded.project_id == "multihop-rerank-example", "Proje kimliği eşleşmeli.")
    require(loaded.language == "tr", "Dil tr olmalı.")
    require(loaded.status == "draft" and loaded.approved_at is None, "Proje taslak kalmalı.")
    current_input_bytes = INPUT.read_bytes()
    require(current_input_bytes == input_bytes, "Kaynak Markdown dosyası değişmemeli.")
    require(
        loaded.source_text == normalize_text(current_input_bytes.decode("utf-8")),
        "Saklanan kaynak, normalizasyon sonrası Markdown dosyasının tamamıyla eşleşmeli.",
    )
    require(len(loaded.units) == 2, "Tam iki birim olmalı.")
    checked_units = []
    for unit, paragraph, (unit_id, unit_type, prefix) in zip(
        loaded.units, selected, specifications, strict=True
    ):
        require((unit.id, unit.type) == (unit_id, unit_type), "Kimlik ve tür eşleşmeli.")
        require(unit.text == paragraph[len(prefix):], "Birim ifadesi değişmemeli.")
        require(unit.origin == "explicit" and unit.span is not None, "Kaynak aralığı olmalı.")
        span = unit.span
        require(span is not None, "Kaynak aralığı eksik.")
        require(0 <= span.start < span.end <= len(loaded.source_text), "Aralık sınır içinde olmalı.")
        require(loaded.source_text[span.start:span.end] == unit.text, "Kaynak dilimi birebir eşleşmeli.")
        checked_units.append({**unit.model_dump(), "source_slice_matches": True})

    computed_hash = sha256(loaded.source_text.encode("utf-8")).hexdigest()
    require(loaded.raw_text_hash == computed_hash, "Kaynak SHA-256 eşleşmeli.")
    verification = {
        "project_file": project_path.relative_to(ROOT).as_posix(),
        "source_file": INPUT.relative_to(ROOT).as_posix(),
        "source_file_unchanged": True,
        "full_normalized_source_matches": True,
        "research_project_reload_passed": True,
        "round_trip_equal": True,
        "status": loaded.status,
        "approved_at": loaded.approved_at,
        "source_length_code_points": len(loaded.source_text),
        "units": checked_units,
        "stored_raw_text_hash": loaded.raw_text_hash,
        "computed_raw_text_hash": computed_hash,
        "source_hash_check_passed": True,
    }
    verification_json = json.dumps(verification, ensure_ascii=False, indent=2)
    with (OUTPUT / "verification.json").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(verification_json + "\n")
    print(verification_json)


if __name__ == "__main__":
    main()
