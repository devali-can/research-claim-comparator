import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from pydantic import ValidationError

import rcc.claim_extractor as extractor
from rcc.contracts.claims import PaperClaim
from rcc.contracts.evidence import Evidence
from rcc.contracts.llm import ClaimCandidate, ClaimExtractorOutput, LLMResponse
from rcc.contracts.paper import PaperBlock
from rcc.llm_client import LLMClient
from rcc.quote_matching import match_quote


class FakeLLMClient(LLMClient):
    """Return a fixed local response and record each generate call."""

    def __init__(self, response_text: str, *, error: Exception | None = None):
        self.response_text = response_text
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        settings: Mapping[str, Any],
    ) -> LLMResponse:
        self.calls.append({"messages": messages, "model": model, "settings": settings})
        if self.error is not None:
            raise self.error
        return LLMResponse(text=self.response_text)


@pytest.fixture
def paper_block() -> PaperBlock:
    return PaperBlock(
        block_id="p2-b3",
        page=2,
        section_path=["Results", "Retrieval"],
        kind="paragraph",
        text="Results: BM25 improved recall. Precision remained stable.",
        in_references=False,
        boxes=[],
    )


@pytest.fixture
def candidate_dict() -> dict[str, str]:
    return {
        "exact_quote": "BM25 improved recall.",
        "claim": "BM25 improved recall.",
        "type": "finding",
        "attribution": "own_result",
        "certainty": "asserted",
    }


@pytest.fixture
def newline_block(paper_block) -> PaperBlock:
    return paper_block.model_copy(
        update={"text": paper_block.text + " F1 skorunu\n%12 art\u0131rm\u0131\u015ft\u0131r."},
    )


@pytest.fixture
def newline_candidate_dict(candidate_dict) -> dict[str, str]:
    quote = "F1 skorunu %12 art\u0131rm\u0131\u015ft\u0131r."
    return {**candidate_dict, "exact_quote": quote, "claim": quote}


@pytest.fixture
def extract_kwargs() -> dict[str, Any]:
    return {
        "model": "fake-model",
        "settings": {"temperature": 0},
        "section_role": "results",
        "start_claim_number": 1,
    }


def test_build_claim_messages_structure_prompt_schema_and_payload(paper_block):
    messages = extractor.build_claim_messages(paper_block)

    assert [message["role"] for message in messages] == ["system", "user"]
    assert all(set(message) == {"role", "content"} for message in messages)
    instructions, schema = messages[0]["content"].split("\n\nJSON \u015femas\u0131:\n")
    assert instructions == extractor._CLAIM_INSTRUCTIONS
    assert json.loads(schema) == ClaimExtractorOutput.model_json_schema()
    assert json.loads(messages[1]["content"]) == {
        "section_path": paper_block.section_path,
        "kind": paper_block.kind,
        "text": paper_block.text,
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param('{"claims": []}', '{"claims": []}', id="plain-json"),
        pytest.param('  {"claims": []}\n', '{"claims": []}', id="outer-whitespace"),
        pytest.param('```json\n{"claims": []}\n```', '{"claims": []}', id="json-fence"),
        pytest.param('```\n{"claims": []}\n```', '{"claims": []}', id="plain-fence"),
        pytest.param('```JSON\n{"claims": []}\n```', '{"claims": []}', id="uppercase-fence"),
        pytest.param('```JsOn\n{"claims": []}\n```', '{"claims": []}', id="mixed-case-fence"),
        pytest.param(' \r\n```JSON\r\n{"claims": []}\r\n``` \r\n', '{"claims": []}', id="crlf"),
        pytest.param('```json\n{\n  "claims": []\n}\n```', '{\n  "claims": []\n}', id="formatted-body"),
        pytest.param('```json {"claims": []} ```', '```json {"claims": []} ```', id="single-line"),
        pytest.param('```json\n{"claims": []}', '```json\n{"claims": []}', id="unclosed"),
        pytest.param('{"claims": []}\n```', '{"claims": []}\n```', id="closing-only"),
        pytest.param('```json\n```', '```json\n```', id="two-lines"),
        pytest.param('```python\n{"claims": []}\n```', '```python\n{"claims": []}\n```', id="other-language"),
        pytest.param('Explanation\n```json\n{}\n```', 'Explanation\n```json\n{}\n```', id="prose-wrapper"),
        pytest.param('', '', id="empty"),
    ],
)
def test_clean_json_text(text, expected):
    assert extractor._clean_json_text(text) == expected


def test_clean_json_text_preserves_fences_inside_json_strings():
    payload = json.dumps({"literal": "```json\nquoted\n```", "claims": []})
    assert extractor._clean_json_text(f"```json\n{payload}\n```") == payload


def test_candidate_schema_order_and_verbatim_quote(candidate_dict):
    schema = ClaimExtractorOutput.model_json_schema()["$defs"]["ClaimCandidate"]
    expected = ["exact_quote", "claim", "type", "attribution", "certainty"]
    assert list(schema["properties"]) == schema["required"] == expected
    assert schema["additionalProperties"] is False
    candidate_dict["exact_quote"] = "  BM25 improved recall.\n"
    output = ClaimExtractorOutput.model_validate_json(json.dumps({"claims": [candidate_dict]}))
    assert output.claims[0].exact_quote == candidate_dict["exact_quote"]


@pytest.mark.parametrize("field", ["type", "attribution", "certainty"])
@pytest.mark.parametrize("mode", ["missing", "invalid"])
def test_candidate_schema_rejects_missing_or_invalid_enum(candidate_dict, field, mode):
    if mode == "missing":
        candidate_dict.pop(field)
    else:
        candidate_dict[field] = "invalid"
    with pytest.raises(ValidationError) as caught:
        ClaimExtractorOutput.model_validate_json(json.dumps({"claims": [candidate_dict]}))
    assert any(error["loc"] == ("claims", 0, field) for error in caught.value.errors())


@pytest.mark.parametrize(
    ("text", "quote", "start", "end"),
    [
        pytest.param(
            "Results: BM25 improved recall. Precision remained stable.",
            "BM25 improved recall.", 9, 30, id="verbatim",
        ),
        pytest.param("prefix alpha suffix", " alpha ", 7, 12, id="trimmed-boundaries"),
    ],
)
def test_build_exact_evidence_returns_source_aligned_evidence(paper_block, text, quote, start, end):
    paper_block = paper_block.model_copy(update={"text": text})
    evidence = extractor.build_exact_evidence(paper_block, quote)

    assert isinstance(evidence, Evidence)
    assert evidence.quote_verified is True
    assert (evidence.match_type, evidence.match_score) == ("exact", 1.0)
    assert (evidence.quote_start, evidence.quote_end) == (start, end)
    assert paper_block.text[evidence.quote_start:evidence.quote_end] == evidence.quote
    assert evidence.quote == quote.strip()
    assert (evidence.block_id, evidence.page, evidence.section_path) == (
        paper_block.block_id, paper_block.page, paper_block.section_path,
    )


@pytest.mark.parametrize(
    ("source_quote", "llm_quote"),
    [
        pytest.param(
            "F1 skorunu\n%12 art\u0131rm\u0131\u015ft\u0131r.",
            "F1 skorunu %12 art\u0131rm\u0131\u015ft\u0131r.",
            id="requested-f1-example",
        ),
        pytest.param("alpha\nbeta\ngamma", "alpha beta gamma", id="multiple-newlines"),
        pytest.param("alpha\nbeta", "alpha beta", id="single-newline-fuzzy-regression"),
        pytest.param("\u00e9 \U0001f680 alpha\nbeta", "\u00e9 \U0001f680 alpha beta", id="unicode"),
    ],
)
def test_build_exact_evidence_accepts_newline_fuzzy_and_preserves_source(
    paper_block, source_quote, llm_quote,
):
    block = paper_block.model_copy(update={"text": f"Prefix: {source_quote} suffix"})
    evidence = extractor.build_exact_evidence(block, llm_quote)

    assert isinstance(evidence, Evidence)
    assert evidence.quote_verified is True
    assert evidence.match_type == "fuzzy"
    assert 0 < evidence.match_score < 1.0
    assert evidence.quote == source_quote
    assert evidence.quote != llm_quote
    assert (evidence.quote_start, evidence.quote_end) == (8, 8 + len(source_quote))
    assert block.text[evidence.quote_start:evidence.quote_end] == evidence.quote
    assert (evidence.block_id, evidence.page, evidence.section_path) == (
        block.block_id, block.page, block.section_path,
    )


@pytest.mark.parametrize("quote", ["", "   \n\t ", "a" * 1201], ids=["empty", "whitespace", "too-long"])
def test_build_exact_evidence_rejects_invalid_quote_before_matching(paper_block, monkeypatch, quote):
    def unexpected_match(*args):
        pytest.fail("Invalid quotes must be rejected before match_quote is called")

    monkeypatch.setattr(extractor, "match_quote", unexpected_match)
    assert extractor.build_exact_evidence(paper_block, quote) is None


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        pytest.param("alpha beta", "hallucination", id="missing"),
        pytest.param("alpha beta", "alpha zeta", id="changed-letter"),
        pytest.param("BM25 improved recall.", "BM26 improved recall.", id="changed-number"),
        pytest.param(
            "F1 skorunu\n%12 art\u0131rm\u0131\u015ft\u0131r.",
            "F1 skorunu %13 art\u0131rm\u0131\u015ft\u0131r.",
            id="changed-number-with-newline",
        ),
    ],
)
def test_build_exact_evidence_rejects_unverified_quotes(paper_block, text, quote):
    block = paper_block.model_copy(update={"text": text})
    assert extractor.build_exact_evidence(block, quote) is None


@pytest.mark.parametrize(
    ("text", "quote", "start", "end"),
    [
        pytest.param("a", "a", 0, 1, id="minimum-length"),
        pytest.param("alpha", "alpha", 0, 5, id="whole-block"),
        pytest.param("alpha alpha", "alpha", 0, 5, id="first-occurrence"),
        pytest.param("\u00e9 \U0001f680 alpha\nbeta", "alpha\nbeta", 4, 14, id="unicode-and-newline"),
        pytest.param("a" * 1200, "a" * 1200, 0, 1200, id="maximum-length"),
    ],
)
def test_build_exact_evidence_handles_character_boundaries(paper_block, text, quote, start, end):
    block = paper_block.model_copy(update={"text": text})
    evidence = extractor.build_exact_evidence(block, quote)
    assert isinstance(evidence, Evidence)
    assert (evidence.quote_start, evidence.quote_end) == (start, end)
    assert block.text[start:end] == evidence.quote == quote


@pytest.mark.parametrize(
    "match_result",
    [
        pytest.param(None, id="no-result"),
        pytest.param(("BM25 improved recall.", 9, 30, "none", 0.0), id="unverified-match-type"),
        pytest.param(("BM25 reduced precision.", 9, 30, "exact", 1.0), id="different-quote"),
        pytest.param(("BM25 improved recall.", 9, 9, "exact", 1.0), id="empty-range"),
        pytest.param(("BM25 improved recall.", 30, 9, "exact", 1.0), id="reversed-range"),
        pytest.param(("BM25 improved recall.", -1, 30, "exact", 1.0), id="negative-start"),
        pytest.param(("BM25 improved recall.", 9, 10000, "exact", 1.0), id="end-out-of-bounds"),
        pytest.param(("BM25 improved recall.", 0, 21, "exact", 1.0), id="wrong-source-slice"),
        pytest.param(("BM25 improved recall.", 9, 29, "exact", 1.0), id="truncated-source-slice"),
        pytest.param(("Results:", 0, 8, "fuzzy", 0.9), id="fuzzy-quote-mismatch"),
    ],
)
def test_build_exact_evidence_rejects_unsafe_match_result(paper_block, candidate_dict, monkeypatch, match_result):
    monkeypatch.setattr(extractor, "match_quote", lambda block_text, quote: match_result)
    assert extractor.build_exact_evidence(paper_block, candidate_dict["exact_quote"]) is None


def test_build_exact_evidence_handles_matcher_value_error(paper_block, candidate_dict, monkeypatch):
    def fail_match(block_text, quote):
        assert block_text == paper_block.text
        assert quote == candidate_dict["exact_quote"]
        raise ValueError("No match")

    monkeypatch.setattr(extractor, "match_quote", fail_match)
    assert extractor.build_exact_evidence(paper_block, candidate_dict["exact_quote"]) is None


def test_build_exact_evidence_keeps_validation_errors_visible(paper_block, candidate_dict, monkeypatch):
    monkeypatch.setattr(
        extractor, "match_quote",
        lambda block_text, quote: (quote, 9, 30, "exact", 0.9),
    )
    with pytest.raises(ValidationError):
        extractor.build_exact_evidence(paper_block, candidate_dict["exact_quote"])


@pytest.mark.parametrize("match_kind", ["exact", "newline-fuzzy"])
def test_build_paper_claim_maps_candidate_and_caller_fields(
    paper_block, candidate_dict, newline_block, newline_candidate_dict, match_kind,
):
    if match_kind == "newline-fuzzy":
        paper_block, candidate_dict = newline_block, newline_candidate_dict
    candidate = ClaimCandidate.model_validate(candidate_dict)
    claim = extractor.build_paper_claim(
        paper_block, candidate, claim_id="PC42", section_role="discussion",
    )

    assert isinstance(claim, PaperClaim)
    assert claim.id == "PC42"
    assert (claim.type, claim.text, claim.attribution, claim.certainty) == (
        candidate.type, candidate.claim, candidate.attribution, candidate.certainty,
    )
    assert claim.section_role == "discussion"
    assert claim.cited_refs == []
    assert claim.conditions is None and "conditions" not in claim.model_fields_set
    assert len(claim.evidence) == 1
    assert claim.evidence[0] == extractor.build_exact_evidence(paper_block, candidate.exact_quote)
    assert claim.evidence[0].quote_verified is True
    expected_type = "fuzzy" if match_kind == "newline-fuzzy" else "exact"
    assert claim.evidence[0].match_type == expected_type
    assert paper_block.text[claim.evidence[0].quote_start:claim.evidence[0].quote_end] == claim.evidence[0].quote
    if match_kind == "newline-fuzzy":
        assert claim.evidence[0].quote == "F1 skorunu\n%12 art\u0131rm\u0131\u015ft\u0131r."
        assert 0 < claim.evidence[0].match_score < 1.0


def test_build_paper_claim_rejects_missing_quote(paper_block, candidate_dict):
    candidate_dict["exact_quote"] = "BM25 reduced precision."
    candidate = ClaimCandidate.model_validate(candidate_dict)
    assert extractor.build_paper_claim(
        paper_block, candidate, claim_id="PC01", section_role="results",
    ) is None


@pytest.mark.parametrize(
    "update",
    [
        pytest.param({"in_references": True}, id="references"),
        pytest.param({"text": ""}, id="empty"),
        pytest.param({"text": "   \n "}, id="whitespace"),
        pytest.param({"text": None}, id="none"),
    ],
)
def test_extract_block_claims_prefilters_without_client_call(paper_block, extract_kwargs, update):
    # Empty/None text is normally rejected by PaperBlock; bypass validation only to test the guard.
    block = paper_block.model_copy(update=update)
    client = FakeLLMClient("not JSON")
    assert extractor.extract_block_claims(block, client, **extract_kwargs) == []
    assert len(client.calls) == 0


@pytest.mark.parametrize(
    ("quotes", "start", "expected_ids"),
    [
        pytest.param(
            ["BM25 improved recall.", "Absent quotation.", "Precision remained stable."],
            5, ["PC05", "PC06"], id="valid-missing-valid",
        ),
        pytest.param(["Absent quotation.", "BM25 improved recall."], 1, ["PC01"], id="missing-first"),
        pytest.param(["Absent quotation."], 1, [], id="all-rejected"),
        pytest.param(
            ["BM25 improved recall.", "Precision remained stable."],
            99, ["PC99", "PC100"], id="three-digit-id",
        ),
    ],
)
def test_extract_block_claims_numbers_only_accepted_candidates(
    paper_block, candidate_dict, extract_kwargs, quotes, start, expected_ids,
):
    candidates = [{**candidate_dict, "exact_quote": quote, "claim": quote} for quote in quotes]
    client = FakeLLMClient(json.dumps({"claims": candidates}))
    extract_kwargs["start_claim_number"] = start
    claims = extractor.extract_block_claims(paper_block, client, **extract_kwargs)

    assert len(claims) == len(expected_ids)
    assert [claim.id for claim in claims] == expected_ids
    accepted_quotes = [quote for quote in quotes if quote in paper_block.text]
    assert [claim.evidence[0].quote for claim in claims] == accepted_quotes
    assert all(claim.section_role == "results" for claim in claims)
    assert all(claim.evidence[0].quote_verified for claim in claims)
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["messages"] == extractor.build_claim_messages(paper_block)
    assert call["model"] == extract_kwargs["model"]
    assert call["settings"] is extract_kwargs["settings"]


@pytest.mark.parametrize("fenced", [False, True], ids=["plain-json", "json-fence"])
def test_extract_block_claims_accepts_exact_and_newline_fuzzy_without_id_gaps(
    newline_block, candidate_dict, newline_candidate_dict, extract_kwargs, fenced,
):
    hallucination = {**candidate_dict, "exact_quote": "BM25 reduced precision."}
    payload = json.dumps({"claims": [candidate_dict, hallucination, newline_candidate_dict]})
    response = f"```json\n{payload}\n```" if fenced else payload
    client = FakeLLMClient(response)
    extract_kwargs["start_claim_number"] = 5

    claims = extractor.extract_block_claims(newline_block, client, **extract_kwargs)

    assert len(client.calls) == 1
    assert len(claims) == 2
    assert [claim.id for claim in claims] == ["PC05", "PC06"]
    assert [claim.text for claim in claims] == [candidate_dict["claim"], newline_candidate_dict["claim"]]
    assert [claim.evidence[0].match_type for claim in claims] == ["exact", "fuzzy"]
    assert claims[0].evidence[0].match_score == 1.0
    assert 0 < claims[1].evidence[0].match_score < 1.0
    assert claims[1].evidence[0].quote == "F1 skorunu\n%12 art\u0131rm\u0131\u015ft\u0131r."
    for claim in claims:
        evidence = claim.evidence[0]
        assert evidence.quote_verified is True
        assert newline_block.text[evidence.quote_start:evidence.quote_end] == evidence.quote


@pytest.mark.parametrize("opening", ["```json", "```", "```JSON"])
def test_extract_block_claims_accepts_fenced_response(paper_block, candidate_dict, extract_kwargs, opening):
    payload = json.dumps({"claims": [candidate_dict]})
    client = FakeLLMClient(f"{opening}\n{payload}\n```")
    claims = extractor.extract_block_claims(paper_block, client, **extract_kwargs)
    assert [claim.id for claim in claims] == ["PC01"]
    assert claims[0].evidence[0].quote == candidate_dict["exact_quote"]
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "invalid_response",
    [
        pytest.param("sensitive response: not JSON", id="malformed-json"),
        pytest.param('{"claims": []} trailing text', id="trailing-prose"),
        pytest.param('```json\n{"claims": []}', id="unclosed-fence"),
        pytest.param({"type": "invalid"}, id="invalid-type"),
        pytest.param({"attribution": "invalid"}, id="invalid-attribution"),
        pytest.param({"certainty": "invalid"}, id="invalid-certainty"),
        pytest.param({"claim": ""}, id="empty-claim"),
        pytest.param({"claim": " \t\n "}, id="whitespace-claim"),
        pytest.param({"exact_quote": ""}, id="empty-quote"),
        pytest.param({"extra": "sensitive field"}, id="extra-field"),
    ],
)
def test_extract_block_claims_reports_two_invalid_responses(
    paper_block, candidate_dict, extract_kwargs, caplog, invalid_response,
):
    if isinstance(invalid_response, str):
        response = invalid_response
    else:
        response = json.dumps({"claims": [{**candidate_dict, **invalid_response}]})
    client = FakeLLMClient(response)
    with caplog.at_level(logging.WARNING, logger="rcc.claim_extractor"):
        with pytest.raises(extractor.ClaimOutputError, match=f"{paper_block.block_id}.*invalid correction"):
            extractor.extract_block_claims(paper_block, client, **extract_kwargs)

    warnings = [record for record in caplog.records if record.name == "rcc.claim_extractor"]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert paper_block.block_id in warnings[0].getMessage()
    assert extract_kwargs["model"] in warnings[0].getMessage()
    assert "requesting one correction" in warnings[0].getMessage()
    assert response not in caplog.text
    assert "sensitive" not in caplog.text
    assert len(client.calls) == 2
    first, second = client.calls
    assert second["messages"][:2] == first["messages"] == extractor.build_claim_messages(paper_block)
    assert second["messages"][2] == {"role": "assistant", "content": response}
    assert "The permitted type values are research_question, method, finding, contribution, limitation, background." in (
        second["messages"][3]["content"]
    )
    assert first["model"] == second["model"] and first["settings"] == second["settings"]


def test_extract_block_claims_rejects_entire_invalid_candidate_batch(
    paper_block, candidate_dict, extract_kwargs,
):
    invalid = {key: value for key, value in candidate_dict.items() if key != "certainty"}
    client = FakeLLMClient(json.dumps({"claims": [candidate_dict, invalid]}))
    with pytest.raises(extractor.ClaimOutputError, match=r"claims.1.certainty"):
        extractor.extract_block_claims(paper_block, client, **extract_kwargs, repair_schema_errors=False)
    assert len(client.calls) == 1


def test_extract_block_claims_accepts_empty_claim_list(paper_block, extract_kwargs, caplog):
    client = FakeLLMClient('{"claims": []}')
    with caplog.at_level(logging.WARNING, logger="rcc.claim_extractor"):
        assert extractor.extract_block_claims(paper_block, client, **extract_kwargs) == []
    assert not [record for record in caplog.records if record.name == "rcc.claim_extractor"]
    assert len(client.calls) == 1


def test_extract_block_claims_preserves_caption_findings(paper_block, candidate_dict, extract_kwargs):
    block = paper_block.model_copy(update={"kind": "figure_caption"})
    client = FakeLLMClient(json.dumps({"claims": [candidate_dict]}))
    assert len(extractor.extract_block_claims(block, client, **extract_kwargs)) == 1
    assert len(client.calls) == 1


def test_extract_block_claims_propagates_client_errors(paper_block, extract_kwargs):
    client = FakeLLMClient("", error=RuntimeError("adapter failed"))
    with pytest.raises(RuntimeError, match="adapter failed") as caught:
        extractor.extract_block_claims(paper_block, client, **extract_kwargs)
    assert paper_block.block_id in caught.value.__notes__[0]
    assert len(client.calls) == 1


def test_extract_block_claims_keeps_evidence_errors_visible(
    paper_block, candidate_dict, extract_kwargs, monkeypatch, caplog,
):
    client = FakeLLMClient(json.dumps({"claims": [candidate_dict]}))
    monkeypatch.setattr(
        extractor, "match_quote",
        lambda block_text, quote: (quote, 9, 30, "exact", 0.9),
    )
    with caplog.at_level(logging.WARNING, logger="rcc.claim_extractor"):
        with pytest.raises(ValidationError):
            extractor.extract_block_claims(paper_block, client, **extract_kwargs)
    assert not [record for record in caplog.records if record.name == "rcc.claim_extractor"]
    assert len(client.calls) == 1


@pytest.mark.parametrize("quote", ["", " \t\n", None], ids=["empty", "whitespace", "none"])
def test_match_quote_rejects_empty_input(quote):
    with pytest.raises(ValueError):
        match_quote("alpha", quote)


def test_match_quote_reports_missing_and_fuzzy_results():
    assert match_quote("alpha", "absent") is None
    assert match_quote("alpha\nbeta", "alpha beta") == ("alpha\nbeta", 0, 10, "fuzzy", 0.9)
