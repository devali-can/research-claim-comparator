import json
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from rcc.compator import build_comparison_messages, compare_unit
from rcc.contracts.claims import PaperClaim
from rcc.contracts.comparison import ContributionResult, HypothesisResult
from rcc.contracts.evidence import Evidence
from rcc.contracts.llm import LLMResponse
from rcc.contracts.project import ProjectUnit
from rcc.llm_client import LLMClient


@pytest.fixture
def candidates():
    def evidence(block_id, quote):
        return Evidence(
            block_id=block_id, page=1, section_path=["Results"], quote=quote,
            quote_verified=True, match_type="exact", match_score=1,
            quote_start=0, quote_end=len(quote),
        )

    return [
        PaperClaim(
            id="PC01", type="finding", text="First finding",
            evidence=[evidence("p1-b1", "first quote"), evidence("p1-b2", "second quote")],
            attribution="own_result", cited_refs=[], certainty="asserted", section_role="results",
        ),
        PaperClaim(
            id="PC02", type="finding", text="Second finding",
            evidence=[evidence("p1-b3", "third quote")],
            attribution="own_result", cited_refs=[], certainty="asserted", section_role="results",
        ),
    ]


def unit(kind="hypothesis"):
    return ProjectUnit(
        id={"hypothesis": "H01", "contribution_claim": "C01", "method": "M01"}[kind],
        type=kind, text="Test unit", origin="user_edited",
    )


def response_payload(**updates):
    return {
        "unit_id": "H01", "relation": "supports", "setting_match": "unclear",
        "supporting_claim_ids": ["PC01"], "rationale": "Local evidence supports the direction.",
        **updates,
    }


def invoke(candidates, payload, project_unit=None):
    call = Mock(return_value=LLMResponse(text=json.dumps(payload)))
    return compare_unit(
        project_unit or unit(), candidates, LLMClient(call), model="test-model", settings={},
    ), call


@pytest.mark.parametrize(("kind", "relation", "result_type"), [
    ("hypothesis", "supports", HypothesisResult),
    ("hypothesis", "contradicts", HypothesisResult),
    ("contribution_claim", "anticipated", ContributionResult),
    ("contribution_claim", "partially_anticipated", ContributionResult),
])
def test_single_call_uses_existing_prompt_and_saved_evidence(candidates, kind, relation, result_type):
    project_unit = unit(kind)
    payload = response_payload(unit_id=project_unit.id, relation=relation, supporting_claim_ids=["PC02", "PC01"])
    call = Mock(return_value=LLMResponse(text="```json\n" + json.dumps(payload) + "\n```"))
    settings = {"thinking": False}
    context = {"PC01": "Original table headers and rows"}
    result = compare_unit(project_unit, candidates, LLMClient(call), model="test-model", settings=settings, source_context=context)

    assert isinstance(result, result_type)
    call.assert_called_once_with(
        build_comparison_messages(project_unit, candidates, context), model="test-model", settings=settings,
    )
    assert [e.claim_id for e in result.evidence] == ["PC02", "PC01", "PC01"]
    for bound, saved in zip(result.evidence, [candidates[1].evidence[0], *candidates[0].evidence]):
        assert bound.model_dump(exclude={"claim_id", "attribution"}) == saved.model_dump(exclude={"claim_id", "attribution"})
        assert bound.attribution == "own_result"
    assert candidates[0].evidence[0].claim_id is None
    assert result.setting_match == "unclear"
    assert result.verification == result.second_pass == "not_run"


@pytest.mark.parametrize(("kind", "relation"), [
    ("hypothesis", "not_addressed"), ("contribution_claim", "not_anticipated"),
])
def test_absence_remains_candidate_scoped_and_satisfies_r3(candidates, kind, relation):
    project_unit = unit(kind)
    result, call = invoke(candidates, response_payload(
        unit_id=project_unit.id, relation=relation, setting_match="same", supporting_claim_ids=[],
    ), project_unit)
    assert result.setting_match is None and result.evidence == []
    assert "2 aday claim" in result.rationale
    assert "PC01, PC02" in result.notes[1]
    assert result.second_pass == "not_run"
    call.assert_called_once()


@pytest.mark.parametrize("payload", [
    [],
    {"unit_id": "H01"},
    response_payload(unit_id="C01"),
    response_payload(supporting_claim_ids="PC01"),
    response_payload(supporting_claim_ids=[1]),
    response_payload(supporting_claim_ids=["PC99"]),
    response_payload(supporting_claim_ids=["PC01", "PC01"]),
    response_payload(supporting_claim_ids=[]),
    response_payload(rationale="  "),
    response_payload(setting_match="unknown"),
    response_payload(setting_match=[]),
    response_payload(relation="anticipated"),
    response_payload(relation=[]),
    response_payload(relation="mixed", supporting_claim_ids=["PC02"]),
    response_payload(evidence=[{"quote": "invented by model"}]),
])
def test_invalid_response_raises_without_retry(candidates, payload):
    call = Mock(return_value=LLMResponse(text=json.dumps(payload)))
    with pytest.raises(ValueError):
        compare_unit(unit(), candidates, LLMClient(call), model="test-model", settings={})
    call.assert_called_once()


def test_mixed_counts_saved_evidence_per_contract(candidates):
    result, _ = invoke(candidates, response_payload(relation="mixed", supporting_claim_ids=["PC01"]))
    assert result.relation == "mixed" and len(result.evidence) == 2


def test_invalid_json_has_clear_error(candidates):
    call = Mock(return_value=LLMResponse(text="not JSON"))
    with pytest.raises(ValueError, match="Invalid comparator JSON for H01"):
        compare_unit(unit(), candidates, LLMClient(call), model="test-model", settings={})
    call.assert_called_once()


def test_invalid_inputs_do_not_call_client(candidates):
    call = Mock()
    for project_unit, selected in [(unit("method"), candidates), (unit(), []), (unit(), [candidates[0]] * 2)]:
        with pytest.raises(ValueError):
            compare_unit(project_unit, selected, LLMClient(call), model="test-model", settings={})
    call.assert_not_called()


def test_rate_limit_propagates_once(candidates):
    error = HTTPError("https://example.invalid", 429, "rate limited", {}, None)
    call = Mock(side_effect=error)
    with pytest.raises(HTTPError) as caught:
        compare_unit(unit(), candidates, LLMClient(call), model="test-model", settings={})
    assert caught.value is error
    call.assert_called_once()
