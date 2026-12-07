"""Freeze case selection, then compare saved dense/hybrid candidates without embeddings."""

import argparse
import hashlib
import json
import runpy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError

from rcc import compator
from rcc.contracts.claims import PaperClaim
from rcc.contracts.paper import ParsedPaper
from rcc.contracts.project import ProjectUnit
from rcc.evren_adapter import EvrenGenerateCall
from rcc.llm_client import LLMClient


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reports/hybrid-retrieval-reference.json"
REPORT = ROOT / "reports/hybrid-retrieval-evaluation.md"
PLAN = ROOT / "reports/hybrid-comparator-case-selection.json"
RESULTS = ROOT / "reports/hybrid-comparator-results.json"
REFERENCE_SHA = "196b840834a91f50f4dd19ad7386d319f097f41b16ed8eeb94f18073813c6d91"
RETRIEVAL_MARKER = "## İki hata düzeltildikten sonraki sabit referans koşusu"
REPORT_MARKER = "## Dense ve hybrid top-5: comparator etkisi"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def prepare():
    assert not PLAN.exists(), "Selection already frozen; do not replace it"
    assert sha(REFERENCE) == REFERENCE_SHA
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    report = REPORT.read_text(encoding="utf-8")
    latest = report.rsplit(RETRIEVAL_MARKER, 1)[1]
    board = []
    for case in reference["cases"]:
        section = latest.split(f"### Yeni koşu: {case['id']}\n", 1)[1].split("\n### ", 1)[0]
        gold = {target["claim_id"] for target in case["relevant"]}
        rankings = {}
        for method in ("Dense", "Hybrid"):
            row = next(line for line in section.splitlines() if line.startswith(f"| {method} |"))
            rankings[method] = [value.strip() for value in row.split("|")[5].split(",")]
            assert len(rankings[method]) == len(set(rankings[method])) == 5
        recalls = {method: len(set(ranking) & gold) / len(gold) for method, ranking in rankings.items()}
        board.append({"case_id": case["id"], "query": case["query"], "gold": sorted(gold),
                      "rankings": rankings, "recall_at_5": recalls,
                      "delta": recalls["Hybrid"] - recalls["Dense"]})
    positive = sorted((item for item in board if item["delta"] > 0), key=lambda item: (-item["delta"], item["case_id"]))
    negative = sorted((item for item in board if item["delta"] < 0), key=lambda item: (item["delta"], item["case_id"]))
    selected = [("largest_gain", positive[0])] if positive else []
    if negative:
        selected.append(("largest_loss", negative[0]))
    assert [item["case_id"] for _, item in selected] == ["D01", "D03"], "Review hypothesis mapping for changed selection"

    helpers = runpy.run_path(str(ROOT / "scripts/run_comparison_example.py"))
    records = json.loads((ROOT / "artifacts/full-paper-thinking-false/results.json").read_text(encoding="utf-8"))
    claims = [PaperClaim.model_validate(item["claim"]) for block in records["blocks"].values() for item in block["claims"]]
    by_id = {claim.id: claim for claim in claims}
    paper = ParsedPaper.model_validate_json((ROOT / "artifacts/p6-b5-reeval-20261128/parsed-paper.json").read_text(encoding="utf-8"))
    hypotheses = {
        "D01": "Geri getirme deneyinde bge-large-en-v1.5 modeli test edilmiştir ve bu modelin Hits@10 sonuçları reranker olmadan ve reranker ile ayrı ayrı raporlanmıştır.",
        "D03": "Haberlerin dil modellerinin eğitiminde görülmüş olma ihtimalini azaltmak amacıyla bilgi tabanındaki haberler 26 Eylül 2023 ile 26 Aralık 2023 arasından seçilmiştir.",
    }
    plan = {
        "frozen_at": datetime.now(timezone(timedelta(hours=3))).isoformat(),
        "selection_before_comparator_calls": True,
        "reference_sha256": REFERENCE_SHA,
        "retrieval_report_sha256": sha(REPORT), "retrieval_section": RETRIEVAL_MARKER,
        "selection_rule": "Largest positive and largest negative hybrid-minus-dense Recall@5; ties by case ID",
        "selection_board": board, "model": helpers["MODEL"], "settings": helpers["SETTINGS"],
        "timeout_seconds": 600, "candidate_limit": 5, "new_embedding_calls": 0,
        "context_rule": "Each candidate receives its evidence blocks in source order, in full, with complete table headers; existing build_source_context helper is used unchanged.",
        "question_to_hypothesis_adapter": "D01/D03 are questions. compare_unit accepts hypothesis/contribution_claim only. The following declarative test hypotheses were fixed before calls, using the original question's factual scope and frozen source facts. Retrieval queries and relevance labels remain unchanged. Both arms get the identical hypothesis text.",
        "production_sha256": {str(path.relative_to(ROOT)): sha(path) for path in sorted((ROOT / "src/rcc").rglob("*.py"))},
        "input_sha256": reference["inputs"], "cases": [],
    }
    for reason, item in selected:
        case_id = item["case_id"]
        unit = ProjectUnit(id="H1" + case_id[1:], type="hypothesis", text=hypotheses[case_id], origin="inferred")
        record = {**item, "selection_reason": reason, "comparator_unit": unit.model_dump(mode="json"), "arms": {}}
        for method in ("Dense", "Hybrid"):
            candidates = [by_id[claim_id] for claim_id in item["rankings"][method]]
            context = helpers["build_source_context"](candidates, paper)
            messages = compator.build_comparison_messages(unit, candidates, context)
            record["arms"][method] = {
                "candidate_ids": [claim.id for claim in candidates],
                "candidates": [claim.model_dump(mode="json") for claim in candidates],
                "source_context": context,
                "source_block_ids": [block.block_id for block in paper.blocks if any(e.block_id == block.block_id for c in candidates for e in c.evidence)],
                "messages": messages, "messages_sha256": object_sha(messages),
                "system_prompt_sha256": object_sha(messages[0]),
            }
        assert record["arms"]["Dense"]["system_prompt_sha256"] == record["arms"]["Hybrid"]["system_prompt_sha256"]
        plan["cases"].append(record)
    PLAN.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Selection saved before any calls: {PLAN.relative_to(ROOT)}")
    print("Selection SHA-256:", sha(PLAN))
    for case in plan["cases"]:
        print(case["case_id"], case["selection_reason"], "Recall@5 delta", case["delta"])


def run(expected_plan_sha):
    assert sha(PLAN) == expected_plan_sha, "Frozen call plan changed"
    assert not RESULTS.exists(), "Results already exist; no automatic retries"
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert sha(REFERENCE) == plan["reference_sha256"] == REFERENCE_SHA
    assert sha(REPORT) == plan["retrieval_report_sha256"]
    for group in ("production_sha256", "input_sha256"):
        for path, expected in plan[group].items():
            assert sha(ROOT / path) == expected, f"Changed input: {path}"
    results = {"plan_sha256": expected_plan_sha, "model": plan["model"], "settings": plan["settings"],
               "new_embedding_calls": 0, "calls": []}
    for case in plan["cases"]:
        unit = ProjectUnit.model_validate(case["comparator_unit"])
        for method in ("Dense", "Hybrid"):
            arm = case["arms"][method]
            candidates = [PaperClaim.model_validate(value) for value in arm["candidates"]]
            assert compator.build_comparison_messages(unit, candidates, arm["source_context"]) == arm["messages"]
            record = {"case_id": case["case_id"], "method": method, "candidate_ids": arm["candidate_ids"],
                      "source_block_ids": arm["source_block_ids"], "messages_sha256": arm["messages_sha256"],
                      "api_attempted": False, "status": "pending"}
            results["calls"].append(record)
            adapter = EvrenGenerateCall(timeout=plan["timeout_seconds"])

            def measured_call(messages, *, model, settings):
                assert messages == arm["messages"] and model == plan["model"] and settings == plan["settings"]
                assert not record["api_attempted"], "Only one call per arm is allowed"
                record["api_attempted"] = True
                response = adapter(messages, model=model, settings=settings)
                record.update(raw_response=response.text, input_tokens=response.input_tokens, output_tokens=response.output_tokens)
                return response

            print(f"Comparator: {case['case_id']} / {method}; 5 aday, retry yok.", flush=True)
            started = perf_counter()
            try:
                result = compator.compare_unit(unit, candidates, LLMClient(measured_call), model=plan["model"],
                                               settings=plan["settings"], source_context=arm["source_context"])
                record.update(status="success", comparison=result.model_dump(mode="json"))
            except Exception as exc:
                if isinstance(exc, HTTPError):
                    reason = f"HTTP {exc.code}"
                elif isinstance(exc, URLError):
                    reason = f"URLError ({type(exc.reason).__name__})"
                elif isinstance(exc, ValueError):
                    reason = str(exc)
                else:
                    reason = type(exc).__name__
                record.update(status="failed", error=reason)
            finally:
                record["seconds"] = perf_counter() - started
                RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Tamamlandı: {case['case_id']} / {method}: {record['status']}", flush=True)
    assert sha(PLAN) == expected_plan_sha and sha(REFERENCE) == REFERENCE_SHA
    assert all(sha(ROOT / path) == expected for path, expected in plan["production_sha256"].items())
    return 0 if all(call["status"] == "success" for call in results["calls"]) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        return 0
    if not args.plan_sha256:
        parser.error("run requires --plan-sha256")
    return run(args.plan_sha256)


if __name__ == "__main__":
    raise SystemExit(main())
