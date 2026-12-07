import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from rcc.contracts.claims import PaperClaim
from rcc.contracts.comparison import ContributionResult, HypothesisResult
from rcc.contracts.evidence import Evidence
from rcc.contracts.project import ProjectUnit
from rcc.llm_client import LLMClient

SYSTEM_PROMPTS: dict[str, str] = {
    "hypothesis": (
        "Proje hipotezini verilen makale claim'leriyle karşılaştır. "
        "relation alanında supports, contradicts, mixed veya not_addressed kullan. "
        "mixed için hem destekleyen hem çelişen kanıt göster."
    ),
    "contribution_claim": (
        "Makalenin proje katkısını ne ölçüde öncelediğini değerlendir. "
        "relation alanında anticipated, partially_anticipated veya "
        "not_anticipated kullan."
    ),
}

OUTPUT_INSTRUCTIONS = """
Yalnızca bir JSON nesnesi döndür. Alanları:
- unit_id: Verilen proje biriminin ID'si.
- relation: Bu birim türü için izin verilen etiketlerden biri.
- rationale: Kararın kısa gerekçesi. Alıntı ekleme.
- setting_match: same, different veya unclear.
- supporting_claim_ids: Kararda dayandığın aday claim ID'lerinin listesi.

Önemli koşullar kaynakta doğrulandığında same, açık bir fark varsa
different, eşleşme için gereken bilgi eksikse unclear kullan.
Bir koşulun belirsizliği tek başına hipotezi çürütmez.

Yokluk etiketlerini verilen aday kümesiyle sınırlı bir ön değerlendirme
olarak kullan. Gerekçede bu kapsamı açıkça belirt.
""".strip()


def build_comparison_messages(
    unit: ProjectUnit,
    candidates: Sequence[PaperClaim],
    source_context: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    system = f"{SYSTEM_PROMPTS[unit.type]}\n\n{OUTPUT_INSTRUCTIONS}"
    context_by_claim = source_context or {}

    parts = [
        f"UNIT_ID: {unit.id}",
        f"UNIT_TEXT:\n{unit.text}",
        "CANDIDATE_CLAIMS:",
    ]

    for claim in candidates:
        candidate_lines = [
            f"[{claim.id}]",
            f"TYPE: {claim.type}",
            f"ATTRIBUTION: {claim.attribution}",
            f"CERTAINTY: {claim.certainty}",
            f"CLAIM: {claim.text}",
        ]

        for evidence in claim.evidence:
            candidate_lines.append(f"QUOTE: {evidence.quote}")

        context = context_by_claim.get(claim.id)
        if context:
            candidate_lines.append(f"SOURCE_CONTEXT:\n{context}")

        parts.append("\n".join(candidate_lines))

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def compare_unit(
    unit: ProjectUnit,
    candidates: Sequence[PaperClaim],
    client: LLMClient,
    *,
    model: str,
    settings: Mapping[str, Any],
    source_context: Mapping[str, str] | None = None,
) -> HypothesisResult | ContributionResult:
    """Compare once, then bind only saved candidate evidence; never retry.

    Absence labels describe the supplied candidates only. No full-paper search,
    semantic verification, or second pass is performed here.
    """
    if unit.type not in SYSTEM_PROMPTS:
        raise ValueError("compare_unit supports only hypothesis and contribution_claim")
    by_id = {claim.id: claim for claim in candidates}
    if not candidates or len(by_id) != len(candidates):
        raise ValueError("Candidates must be non-empty and have unique IDs")

    messages = build_comparison_messages(unit, candidates, source_context)
    response = client.generate(messages, model=model, settings=settings)
    text = response.text.strip()
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in {"```", "```json"} and lines[-1].strip() == "```":
        text = "\n".join(lines[1:-1]).strip()
    try:
        output = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid comparator JSON for {unit.id}") from exc

    required = {"unit_id", "relation", "rationale", "setting_match", "supporting_claim_ids"}
    if not isinstance(output, dict) or set(output) != required:
        raise ValueError(f"Comparator response for {unit.id} must contain exactly {sorted(required)}")
    if output["unit_id"] != unit.id:
        raise ValueError(f"Comparator unit_id does not match {unit.id}")
    ids = output["supporting_claim_ids"]
    if not isinstance(ids, list) or any(not isinstance(cid, str) for cid in ids):
        raise ValueError("supporting_claim_ids must be a list of strings")
    if len(ids) != len(set(ids)):
        raise ValueError("supporting_claim_ids must not contain duplicates")
    if not set(ids) <= set(by_id):
        raise ValueError("supporting_claim_ids contains an ID outside the candidate set")
    if not isinstance(output["rationale"], str) or not output["rationale"].strip():
        raise ValueError("Comparator rationale must be a non-empty string")
    setting = output["setting_match"]
    if setting is not None and (not isinstance(setting, str) or setting not in {"same", "different", "unclear"}):
        raise ValueError("Invalid comparator setting_match")
    labels = (
        {"supports", "contradicts", "mixed", "not_addressed"}
        if unit.type == "hypothesis"
        else {"anticipated", "partially_anticipated", "not_anticipated"}
    )
    relation = output["relation"]
    if not isinstance(relation, str) or relation not in labels:
        raise ValueError(f"Invalid comparator relation for {unit.type}")

    evidence = [
        Evidence.model_validate({
            **saved.model_dump(mode="json"),
            "claim_id": cid,
            "attribution": by_id[cid].attribution,
        })
        for cid in ids
        for saved in by_id[cid].evidence
    ]
    rationale = output["rationale"]
    notes = []
    if relation in {"not_addressed", "not_anticipated"}:
        # R3: an absence label has no setting_match. Its scope stays local.
        setting = None
        rationale = f"Verilen {len(candidates)} aday claim ile sınırlı ön değerlendirme: {rationale}"
        notes = [
            "Makale geneline ilişkin yokluk doğrulanmadı; ikinci geçiş yapılmadı.",
            "Değerlendirilen aday ID'leri: " + ", ".join(by_id),
        ]
    result_type = HypothesisResult if unit.type == "hypothesis" else ContributionResult
    try:
        return result_type(
            unit_id=unit.id, unit_type=unit.type, relation=relation,
            setting_match=setting, rationale=rationale, evidence=evidence,
            verification="not_run", verification_note=None,
            second_pass="not_run", notes=notes,
        )
    except ValidationError as exc:
        message = exc.errors(include_url=False)[0]["msg"]
        raise ValueError(f"Comparator result for {unit.id} violates comparison contract: {message}") from exc
