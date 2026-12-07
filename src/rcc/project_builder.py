from datetime import UTC, datetime

from rcc.contracts.project import Language, ProjectUnit, ResearchProject
from rcc.text_utils import normalize_text, sha256_hex

def build_project(
        source_text :str,
        units = list[ProjectUnit](),
        *,
        project_id: str,
        language: Language,
) -> ResearchProject:

    normalized_text = normalize_text(source_text)
    text_hash = sha256_hex(normalized_text)# modelde kullanılan normalize edilmiş metni hashler.
    # text.utils.py içindeki funcları kullanarak normalize edip hashledik.

    return ResearchProject(
        project_id = project_id,
        language = language,
        source_text = normalized_text,
        raw_text_hash = text_hash,
        schema_version = "0.1",
        version = 1,
        status = "draft",
        units = units,
        created_at = datetime.now(tz=UTC),
        title = None
    )