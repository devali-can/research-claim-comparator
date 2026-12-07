from rcc.project_builder import build_project
from rcc.text_utils import sha256_hex

project = build_project(
    "  Fikir\r\n  ",
    [],
    project_id="ilk-deneme",
    language="tr",
)

assert project.source_text == "  Fikir\n  "
assert project.raw_text_hash == sha256_hex("  Fikir\n  ")
assert project.status == "draft"

print("İlk deneme geçti.")