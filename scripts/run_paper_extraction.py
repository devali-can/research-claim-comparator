"""Resume block extraction from a validated ParsedPaper and an atomic JSON ledger.

Bootstrap once with --seed PATH --initialize-only, then run without --seed.
Only this script observes transport headers; the existing adapter, prompt,
contracts and response cache are used unchanged. Credentials stay in the env.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError

from pydantic import ValidationError

from rcc import evren_adapter
from rcc.claim_extractor import _clean_json_text, build_claim_messages, extract_block_claims
from rcc.contracts.claims import PaperClaim
from rcc.contracts.paper import ParsedPaper
from rcc.contracts.llm import ClaimExtractorOutput
from rcc.llm_cache import CachedLLMClient
from rcc.llm_client import LLMClient
from rcc.paper_claim_pipeline import section_role


MODEL = "qwen3.8-flash-next"
SETTINGS = {"thinking": False}
TIMEOUT = 600.0
COMPLETE = {"success_claims", "empty_valid", "all_candidates_unverified"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sanitized(value):
    secret = os.environ.get("EVREN_API_KEY", "")
    sensitive = {"api_key", "x_api_key", "authorization", "cookie", "set_cookie",
                 "access_token", "refresh_token", "password", "secret"}
    if isinstance(value, dict):
        return {key: ("[REDACTED]" if key.lower().replace("-", "_") in sensitive
                      else sanitized(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitized(item) for item in value]
    if isinstance(value, str) and secret:
        return value.replace(secret, "[REDACTED]")
    return value


def emit(value):
    print(json.dumps(sanitized(value), ensure_ascii=False), flush=True)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                mode="w", encoding="utf-8", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(sanitized(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def safe_headers(headers):
    allowed = {"date", "retry-after", "ratelimit", "ratelimit-policy", "request-id",
               "x-request-id", "x-correlation-id", "correlation-id", "x-amzn-requestid"}
    return {key: value for key, value in headers.items()
            if key.lower() in allowed or key.lower().startswith(
                ("ratelimit-", "x-ratelimit-", "x-rate-limit-"))}


def http_error_details(exc, block_id):
    headers = safe_headers(exc.headers or {})
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"text": raw}
    except Exception as error:
        body = {"body_read_error": str(error)}
    finally:
        exc.close()
    return sanitized({"http_status": exc.code, "block_id": block_id,
                      "observed_at_utc": utc_now(), "body": body, "headers": headers})


def reset_epoch(value, now, *, retry_after=False):
    """Read explicit dates/durations and EVREN's observed Unix reset timestamp.

    Ambiguous bare reset numbers are not interpreted as a guessed window.
    """
    value = value.strip()
    try:
        number = float(value)
        if retry_after:
            return now + max(0.0, number)
        return number if number >= 1_000_000_000 else None
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(value).timestamp()
    except (ValueError, TypeError, OverflowError):
        pass
    pieces = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", value)
    if pieces and "".join(number + unit for number, unit in pieces) == value:
        return now + sum(float(number) * {"ms": .001, "s": 1, "m": 60, "h": 3600}[unit]
                         for number, unit in pieces)
    return None


def limit_wait(headers, now=None):
    now = time.time() if now is None else now
    lower = {key.lower(): value for key, value in headers.items()}
    exhausted = []
    for key, value in lower.items():
        if "remaining" in key:
            try:
                if float(value) <= 0:
                    exhausted.append(key)
            except ValueError:
                pass
    if not exhausted and "retry-after" not in lower:
        return None, False
    deadlines = []
    for key, value in lower.items():
        if "reset" not in key and key != "retry-after":
            continue
        dimension = next((name for name in ("requests", "tokens") if name in key), None)
        if dimension and not any(dimension in item for item in exhausted):
            continue
        parsed = reset_epoch(value, now, retry_after=key == "retry-after")
        if parsed is not None:
            deadlines.append(parsed + 1.0)
    return (max(deadlines) if deadlines else None), bool(exhausted and not deadlines)


def record_claims(record):
    return [PaperClaim.model_validate(item.get("claim", item))
            for item in record.get("claims", [])]


def configuration(paper):
    system_message = build_claim_messages(paper.blocks[0])[0]["content"]
    return {"model": MODEL, "settings": SETTINGS, "timeout": TIMEOUT,
            "prompt_schema_sha256": sha256(system_message.encode("utf-8")).hexdigest()}


def validate_state(paper, state):
    if state["paper_id"] != paper.paper_id or state["config"] != configuration(paper):
        raise ValueError("Paper identity, prompt/schema, model or settings mismatch")
    blocks = {block.block_id: block for block in paper.blocks}
    hashes = {key: sha256(block.text.encode("utf-8")).hexdigest() for key, block in blocks.items()}
    if state["source_block_hashes"] != hashes:
        raise ValueError("ParsedPaper source block text changed")
    claims = []
    for block_id, record in state["blocks"].items():
        if block_id not in blocks or blocks[block_id].in_references:
            raise ValueError(f"Unknown or reference block in results: {block_id}")
        if record["status"] not in COMPLETE:
            continue
        block = blocks[block_id]
        if record.get("source_text") != block.text:
            raise ValueError(f"Original block text mismatch: {block_id}")
        items = record_claims(record)
        if record["accepted"] != len(items) or record["candidates"] != len(items) + record["dropped_unverified"]:
            raise ValueError(f"Claim counts disagree: {block_id}")
        if (record["status"] == "success_claims") != bool(items):
            raise ValueError(f"Claim status disagrees: {block_id}")
        if record["status"] == "empty_valid" and record["candidates"] != 0:
            raise ValueError(f"Invalid response cannot be an empty result: {block_id}")
        for claim in items:
            for evidence in claim.evidence:
                start, end = evidence.quote_start, evidence.quote_end
                if (evidence.block_id != block_id or evidence.page != block.page
                        or evidence.section_path != block.section_path or start is None or end is None
                        or not 0 <= start < end <= len(block.text)
                        or block.text[start:end] != evidence.quote):
                    raise ValueError(f"Evidence source mismatch: {claim.id}")
        claims.extend(items)
    numbers = sorted(int(claim.id[2:]) for claim in claims)
    if numbers != list(range(1, len(claims) + 1)):
        raise ValueError("Claim IDs must be unique and contiguous")
    return claims


def summarize(paper, state):
    complete = [record for record in state["blocks"].values() if record["status"] in COMPLETE]
    claims = [claim for record in complete for claim in record_claims(record)]
    completed_ids = {record["block_id"] for record in complete}
    pending = [block.block_id for block in paper.blocks
               if not block.in_references and block.block_id not in completed_ids]
    turkish = []
    citations_lost = []
    for claim in claims:
        view = claim.text.casefold().replace("g\u00fcnther", "")
        if re.search("[\u00e7\u011f\u0131\u00f6\u015f\u00fc]", view):
            turkish.append(claim.id)
        quote = " ".join(e.quote for e in claim.evidence)
        years = re.findall(r"\([^()]*\b((?:19|20)\d{2})[a-z]?[^()]*\)", quote)
        if any(year not in claim.text for year in years):
            citations_lost.append(claim.id)
    return {"completed_blocks": len(complete), "status_counts": dict(Counter(r["status"] for r in complete)),
            "references_skipped": sum(block.in_references for block in paper.blocks),
            "remaining_blocks": len(pending), "remaining_block_ids": pending,
            "claims": len(claims), "next_claim_number": len(claims) + 1,
            "evidence_count": sum(len(claim.evidence) for claim in claims),
            "turkish_language_review_ids": turkish, "citation_loss_review_ids": citations_lost}


def initialize(paper, seed):
    if seed["paper_id"] != paper.paper_id:
        raise ValueError("Seed paper_id mismatch")
    records = seed["completed_blocks"]
    if len({record["block_id"] for record in records}) != len(records):
        raise ValueError("Duplicate seed blocks")
    state = {"version": 1, "paper_id": paper.paper_id, "config": configuration(paper),
             "source_block_hashes": {b.block_id: sha256(b.text.encode("utf-8")).hexdigest() for b in paper.blocks},
             "blocks": {record["block_id"]: record for record in records}, "runs": [],
             "historical_runs": seed.get("historical_runs", []),
             "missing_historical_fields": seed.get("missing_historical_fields", []),
             "next_request_at": None, "updated_at_utc": utc_now()}
    if any(record["status"] not in COMPLETE for record in records):
        raise ValueError("Seed contains incomplete results")
    claims = validate_state(paper, state)
    state["summary"] = summarize(paper, state)
    expected = (seed["expected_completed_blocks"], seed["expected_claims"],
                seed["expected_next_claim_number"], seed["expected_first_pending_block"])
    actual = (len(records), len(claims), len(claims) + 1,
              next(iter(state["summary"]["remaining_block_ids"]), None))
    if actual != expected:
        raise ValueError(f"Incomplete seed: {actual!r} != {expected!r}")
    return state


def run(paper, state, output, cache_dir):
    claims_before = validate_state(paper, state)
    pending_ids = summarize(paper, state)["remaining_block_ids"]
    pending_set = set(pending_ids)
    pending = [b for b in paper.blocks if b.block_id in pending_set]
    next_number = len(claims_before) + 1
    started = time.perf_counter()
    current = {"started_at_utc": utc_now(), "status": "running", "starting_claim_number": next_number,
               "initial_pending_blocks": len(pending), "api_calls": 0, "cache_hits": 0,
               "api_seconds": 0.0, "wait_seconds": 0.0, "attempts": []}
    state["runs"].append(current)

    def save():
        current["elapsed_seconds"] = time.perf_counter() - started
        current["input_tokens_known"] = sum(r.get("input_tokens") or 0 for r in current["attempts"] if r["api_calls"])
        current["output_tokens_known"] = sum(r.get("output_tokens") or 0 for r in current["attempts"] if r["api_calls"])
        current["unknown_usage_blocks"] = [r["block_id"] for r in current["attempts"]
                                             if r["api_calls"] and (r.get("input_tokens") is None or r.get("output_tokens") is None)]
        current["status_counts"] = dict(Counter(r["status"] for r in current["attempts"]))
        current["completed_blocks"] = sum(r["status"] in COMPLETE for r in current["attempts"])
        current["failed_blocks"] = sum(r["status"] == "failed" for r in current["attempts"])
        current["not_attempted_blocks"] = len(pending) - len(current["attempts"])
        current["claims_added"] = sum(len(r["claims"]) for r in current["attempts"] if r["status"] in COMPLETE)
        state["summary"] = summarize(paper, state)
        state["updated_at_utc"] = utc_now()
        atomic_json(output, state)

    save()
    try:
        for block in pending:
            record = {"block_id": block.block_id, "source_text": block.text,
                      "section_role": section_role(block), "status": "in_progress",
                      "api_calls": 0, "cache_hit": False, "input_tokens": None, "output_tokens": None,
                      "claims": [], "started_at_utc": utc_now()}
            current["attempts"].append(record)
            state["blocks"][block.block_id] = record
            responses = []
            emit({"event": "block_start", "block_id": block.block_id, "start_claim_number": next_number})

            def transport(messages, *, model, settings):
                deadline = state.get("next_request_at")
                if deadline and deadline > time.time():
                    emit({"event": "rate_wait", "until_utc": datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
                          "seconds": deadline - time.time()})
                    wait_started = time.perf_counter()
                    try:
                        while deadline > time.time():
                            time.sleep(min(1.0, deadline - time.time()))
                    finally:
                        current["wait_seconds"] += time.perf_counter() - wait_started
                if record["api_calls"]:
                    raise RuntimeError("Automatic retry is forbidden")
                record["api_calls"] = 1
                current["api_calls"] += 1
                save()
                original_open = evren_adapter.urlopen

                def observed_open(request, *, timeout):
                    response = original_open(request, timeout=timeout)
                    record["response_headers"] = safe_headers(response.headers)
                    return response

                # Scoped observation only; no adapter source or external contract changes.
                evren_adapter.urlopen = observed_open
                call_started = time.perf_counter()
                try:
                    response = evren_adapter.EvrenGenerateCall(timeout=TIMEOUT)(messages, model=model, settings=settings)
                    secret = os.environ.get("EVREN_API_KEY", "")
                    if secret and secret in response.text:
                        raise ValueError("Response contained credentials; refusing to cache it")
                    record.update(raw_response=response.text, input_tokens=response.input_tokens,
                                  output_tokens=response.output_tokens)
                    return response
                except HTTPError as exc:
                    record["http_diagnostic"] = http_error_details(exc, block.block_id)
                    raise
                finally:
                    evren_adapter.urlopen = original_open
                    record["api_seconds"] = time.perf_counter() - call_started
                    current["api_seconds"] += record["api_seconds"]
                    headers = record.get("response_headers", record.get("http_diagnostic", {}).get("headers", {}))
                    deadline, unknown = limit_wait(headers)
                    if deadline is not None:
                        state["next_request_at"] = deadline
                    record["exhausted_limit_without_reset"] = unknown
                    save()

            cached = CachedLLMClient(LLMClient(transport), cache_dir,
                                     provider_id=evren_adapter._CHAT_COMPLETIONS_URL)

            def capture(messages, *, model, settings):
                response = cached.generate(messages, model=model, settings=settings)
                if not record["api_calls"]:
                    record["cache_hit"] = True
                    current["cache_hits"] += 1
                responses.append(response)
                record.update(raw_response=response.text, input_tokens=response.input_tokens, output_tokens=response.output_tokens)
                return response

            phase = "extract"
            try:
                claims = extract_block_claims(block, LLMClient(capture), model=MODEL, settings=SETTINGS,
                                              section_role=record["section_role"], start_claim_number=next_number,
                                              repair_schema_errors=False)
                phase = "model_output_schema"
                candidate_output = ClaimExtractorOutput.model_validate_json(_clean_json_text(responses[0].text))
                phase = "evidence_and_ids"
                if [c.id for c in claims] != [f"PC{n:02d}" for n in range(next_number, next_number + len(claims))]:
                    raise ValueError("Unexpected claim IDs")
                record.update(status="success_claims" if claims else
                              ("empty_valid" if not candidate_output.claims else "all_candidates_unverified"),
                              candidates=len(candidate_output.claims), accepted=len(claims),
                              dropped_unverified=len(candidate_output.claims) - len(claims),
                              claims=[{"claim": c.model_dump(mode="json")} for c in claims])
                validate_state(paper, state)
                next_number += len(claims)
            except Exception as exc:
                record.update(status="failed", error_phase=phase, error_type=type(exc).__name__, error=str(exc))
                if isinstance(exc, ValidationError):
                    record["schema_errors"] = exc.errors(include_url=False)
                if record.get("http_diagnostic", {}).get("http_status") == 429:
                    current["status"] = "stopped_429"
                elif phase == "evidence_and_ids":
                    current["status"] = "stopped_integrity_error"
            save()
            emit({"event": "block_done", "block_id": block.block_id, "status": record["status"],
                  "accepted": record.get("accepted"), "api_seconds": record.get("api_seconds", 0),
                  "input_tokens": record.get("input_tokens"), "output_tokens": record.get("output_tokens"),
                  "headers": record.get("response_headers"), "http_diagnostic": record.get("http_diagnostic"),
                  "claims": record.get("claims", [])})
            if current["status"] != "running":
                break
            if record.get("exhausted_limit_without_reset"):
                current["status"] = "stopped_missing_reset"
                break
        if current["status"] == "running":
            current["status"] = ("completed_with_errors" if any(r["status"] == "failed"
                                                               for r in current["attempts"]) else "completed")
    except KeyboardInterrupt:
        current["status"] = "interrupted"
    finally:
        save()
    emit({"event": "summary", "output": str(Path(output).resolve()),
          "run": {k: v for k, v in current.items() if k != "attempts"}, "summary": state["summary"]})
    return 0 if current["status"] == "completed" else 2


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed-paper", type=Path,
                        default=Path("artifacts/p6-b5-reeval-20261128/parsed-paper.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/full-paper-thinking-false/results.json"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    paper = ParsedPaper.model_validate_json(args.parsed_paper.read_text(encoding="utf-8"))
    if args.output.exists():
        if args.seed:
            raise ValueError("Output already exists; omit --seed to resume")
        state = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        if args.seed is None:
            raise ValueError("A validated --seed is required for the first run")
        state = initialize(paper, json.loads(args.seed.read_text(encoding="utf-8")))
    validate_state(paper, state)
    state["summary"] = summarize(paper, state)
    if args.validate_only:
        emit({"event": "validated", "summary": state["summary"]})
        return 0
    atomic_json(args.output, state)
    if args.initialize_only:
        emit({"event": "initialized", "output": str(args.output.resolve()), "summary": state["summary"]})
        return 0
    return run(paper, state, args.output, args.cache_dir or args.output.parent / "cache")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        emit({"event": "fatal_error", "error_type": type(error).__name__, "error": str(error)})
        raise SystemExit(1)
