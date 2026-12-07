"""Wire saved records to retrieval and compare_unit; --smoke-test stays offline.

The expected comparator interface is compare_unit(unit, candidates, client,
*, model, settings, source_context) -> UnitComparison. It must be provided by
rcc.compator; this example does not implement comparison or parse LLM output.
"""

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError

import torch
from pydantic import TypeAdapter

from rcc import compator
from rcc.contracts.claims import PaperClaim
from rcc.contracts.comparison import UnitComparison
from rcc.contracts.evidence import Evidence
from rcc.contracts.paper import ParsedPaper
from rcc.contracts.project import ProjectUnit, ResearchProject
from rcc.evren_adapter import EvrenGenerateCall, embed_texts
from rcc.llm_client import LLMClient
from rcc.retrieval import rank_claims


PROJECT_PATH = Path("artifacts/multihop-rerank-example/project.json")
RESULTS_PATH = Path("artifacts/full-paper-thinking-false/results.json")
PAPER_PATH = Path("artifacts/p6-b5-reeval-20261128/parsed-paper.json")
MODEL = "qwen3.8-flash-next"
SETTINGS = {"thinking": False, "temperature": 0}
SUPPORTED_TYPES = {"hypothesis", "contribution_claim"}
COMPARISON = TypeAdapter(UnitComparison)


def load_records() -> tuple[ResearchProject, list[PaperClaim], ParsedPaper]:
    project = ResearchProject.model_validate_json(PROJECT_PATH.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    claims = [
        PaperClaim.model_validate(saved["claim"])
        for record in results["blocks"].values()
        for saved in record["claims"]
    ]
    paper = ParsedPaper.model_validate_json(PAPER_PATH.read_text(encoding="utf-8"))
    if paper.paper_id != results["paper_id"]:
        raise ValueError("ParsedPaper and claim records have different paper IDs")
    if not claims or len({c.id for c in claims}) != len(claims):
        raise ValueError("Expected a non-empty claim list with unique IDs")
    return project, claims, paper


def build_source_context(candidates: Sequence[PaperClaim], paper: ParsedPaper) -> dict[str, str]:
    """Pass original evidence blocks, including complete original table headers."""
    blocks = {b.block_id: b for b in paper.blocks}
    context = {}
    for claim in candidates:
        block_ids = set()
        for evidence in claim.evidence:
            block = blocks[evidence.block_id]
            if (
                block.page != evidence.page
                or evidence.quote_start is None
                or evidence.quote_end is None
                or block.text[evidence.quote_start:evidence.quote_end] != evidence.quote
            ):
                raise ValueError(f"Saved evidence does not match source: {claim.id}")
            block_ids.add(block.block_id)
        context[claim.id] = "\n\n".join(
            f"[{block.block_id}; page={block.page}; kind={block.kind}]\n{block.text}"
            for block in paper.blocks if block.block_id in block_ids
        )
    return context


def bind_and_validate(
    result: UnitComparison, unit: ProjectUnit, candidates: Sequence[PaperClaim]
) -> UnitComparison:
    """Accept only candidate evidence already present in the saved records."""
    result = COMPARISON.validate_python(result.model_dump(mode="json"))
    if result.unit_id != unit.id or result.unit_type != unit.type:
        raise ValueError("Comparator returned a different project unit")
    by_id = {claim.id: claim for claim in candidates}
    bound = []
    for evidence in result.evidence:
        if evidence.claim_id not in by_id:
            raise ValueError("Comparator evidence claim ID is outside the candidate set")
        claim = by_id[evidence.claim_id]
        saved = next((
            item for item in claim.evidence
            if item.model_dump(exclude={"claim_id", "attribution"})
            == evidence.model_dump(exclude={"claim_id", "attribution"})
        ), None)
        if saved is None:
            raise ValueError(f"Comparator evidence is not saved evidence for {claim.id}")
        bound.append(Evidence.model_validate({
            **saved.model_dump(mode="json"),
            "claim_id": claim.id,
            "attribution": claim.attribution,
        }))
    return COMPARISON.validate_python({
        **result.model_dump(mode="json"),
        "evidence": [item.model_dump(mode="json") for item in bound],
    })


def run_comparisons(
    project: ResearchProject,
    claims: list[PaperClaim],
    paper: ParsedPaper,
    *,
    embedder: Callable,
    compare: Callable,
    client: LLMClient,
) -> list[dict]:
    units_by_id = {unit.id: unit for unit in project.units}
    units = [units_by_id[unit_id] for unit_id in ("H01", "C01")]
    if any(unit.type not in SUPPORTED_TYPES for unit in units):
        raise ValueError("Only hypothesis and contribution_claim units are supported")
    claim_ids = [claim.id for claim in claims]
    claim_texts = [claim.text for claim in claims]
    by_id = {claim.id: claim for claim in claims}
    started = perf_counter()
    claim_embeddings = embedder(claim_texts)
    print(f"Makale: {len(claims)} aday; tensor={list(claim_embeddings.shape)}; süre={perf_counter()-started:.3f} sn")
    results = []
    for unit in units:
        query = embedder([unit.text])
        matches = rank_claims(query, claim_embeddings, claim_ids, top_k=5)
        selected_ids = [cid for cid, _ in matches]
        if (
            len(selected_ids) != min(5, len(claims))
            or len(set(selected_ids)) != len(selected_ids)
            or not set(selected_ids) <= set(by_id)
        ):
            raise ValueError("Retrieval returned invalid candidate IDs")
        candidates = [by_id[cid] for cid in selected_ids]
        context = build_source_context(candidates, paper)
        print(f"{unit.id} top-5: {selected_ids}", flush=True)
        started = perf_counter()
        comparison = compare(
            unit, candidates, client,
            model=MODEL, settings=dict(SETTINGS), source_context=context,
        )
        comparison = bind_and_validate(comparison, unit, candidates)
        record = {
            "unit_id": unit.id, "top5": matches,
            "query_shape": list(query.shape),
            "comparison_seconds": perf_counter() - started,
            "comparison": comparison.model_dump(mode="json"),
        }
        results.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    return results


def smoke_test(project: ResearchProject, claims: list[PaperClaim], paper: ParsedPaper) -> None:
    """Use controlled vectors and a comparator spy; these are not model results."""
    from unittest.mock import patch

    expected = {
        "H01": ["PC78", "PC74", "PC93", "PC92", "PC05"],
        "C01": ["PC78", "PC74", "PC24", "PC05", "PC93"],
    }
    ids = [claim.id for claim in claims]
    units = {unit.id: unit for unit in project.units}
    calls, embedded = [], []

    def fake_embed(texts):
        embedded.append(list(texts))
        if len(embedded) == 1:
            assert list(texts) == [claim.text for claim in claims]
            return torch.eye(len(claims))
        unit_id = ("H01", "C01")[len(embedded) - 2]
        assert list(texts) == [units[unit_id].text]
        query = torch.zeros((1, len(claims)))
        for weight, cid in zip(range(5, 0, -1), expected[unit_id]):
            query[0, ids.index(cid)] = weight
        return query

    def comparator_spy(unit, candidates, client, *, model, settings, source_context):
        assert [claim.id for claim in candidates] == expected[unit.id]
        assert all(isinstance(claim, PaperClaim) for claim in candidates)
        assert all(claim is claims[ids.index(claim.id)] for claim in candidates)
        assert model == MODEL and settings == SETTINGS
        messages = compator.build_comparison_messages(unit, candidates, source_context)
        for claim in candidates:
            for evidence in claim.evidence:
                block = next(b for b in paper.blocks if b.block_id == evidence.block_id)
                assert block.text in source_context[claim.id]
                if block.kind == "table":
                    header = next(line for line in block.text.splitlines() if line.startswith("|"))
                    assert header in messages[1]["content"]
        calls.append(unit.id)
        # A fixed test fixture exercises evidence binding; no stance is inferred.
        evidence = candidates[0].evidence[0].model_copy(update={"claim_id": candidates[0].id})
        return COMPARISON.validate_python({
            "unit_id": unit.id, "unit_type": unit.type,
            "relation": "supports" if unit.type == "hypothesis" else "anticipated",
            "setting_match": "unclear", "rationale": "Duman testi sabit verisi; gerçek model kararı değildir.",
            "evidence": [evidence], "verification": "not_run", "verification_note": None,
            "second_pass": "not_run", "notes": ["OFFLINE TEST FIXTURE"],
        })

    def no_network(*args, **kwargs):
        raise AssertionError("Network is forbidden during the smoke test")

    print("ÇEVRİMDIŞI DUMAN TESTİ: kontrollü vektörler ve comparator spy; gerçek API sonucu değildir.")
    with patch("rcc.evren_adapter.urlopen", side_effect=no_network):
        results = run_comparisons(
            project, claims, paper, embedder=fake_embed,
            compare=comparator_spy, client=LLMClient(no_network),
        )
    assert calls == ["H01", "C01"] and len(embedded) == 3
    assert len(results) == 2
    # Reject valid-looking results that refer to an excluded ID or changed quote.
    result = COMPARISON.validate_python(results[0]["comparison"])
    candidates = [claims[ids.index(cid)] for cid in expected["H01"]]
    excluded_id = next(cid for cid in ids if cid not in expected["H01"])
    for change in (
        {"claim_id": excluded_id},
        {"quote": result.evidence[0].quote + " changed"},
    ):
        invalid = result.model_copy(update={
            "evidence": [result.evidence[0].model_copy(update=change)],
        })
        try:
            bind_and_validate(invalid, units["H01"], candidates)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid evidence was accepted")
    print("DUMAN TESTİ GEÇTİ: doğru adaylar, tablo başlıkları, Evidence bağlama; aday dışı ID ve değiştirilmiş alıntı reddedildi. API çağrısı: 0.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Run the offline wiring check")
    args = parser.parse_args()
    project, claims, paper = load_records()
    if args.smoke_test:
        smoke_test(project, claims, paper)
        return 0
    compare = getattr(compator, "compare_unit", None)
    if not callable(compare):
        print("Gerçek koşu yapılamadı: rcc.compator.compare_unit henüz tanımlı değil. API çağrısı yapılmadı.")
        return 2
    try:
        run_comparisons(
            project, claims, paper, embedder=embed_texts, compare=compare,
            client=LLMClient(EvrenGenerateCall(timeout=600.0)),
        )
    except HTTPError as exc:
        print(f"HTTP {exc.code}: koşu durduruldu; retry yapılmadı.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
