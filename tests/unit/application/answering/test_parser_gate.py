import pytest

from search_agent.application.answering import AnswerFormatError, AnswerParser, ClaimGate
from search_agent.domain import GateStatus

from .fakes import prepared


def test_parser_builds_numbered_citations_and_gate_accepts_verbatim_quote() -> None:
    raw = """{
      "claims": [{
        "text": "A verified snapshot is required.",
        "citations": [{"evidence_id": "evidence-1", "quote": "verified snapshot"}]
      }]
    }"""
    evidence = prepared().evidence

    draft = AnswerParser().parse(raw, evidence)
    decision = ClaimGate().evaluate(draft, evidence)

    assert draft.text == "A verified snapshot is required. [1]"
    assert decision.status is GateStatus.PASS


def test_parser_rejects_unknown_evidence() -> None:
    raw = """{
      "claims": [{
        "text": "Unsupported.",
        "citations": [{"evidence_id": "invented"}]
      }]
    }"""
    with pytest.raises(AnswerFormatError, match="unknown evidence"):
        AnswerParser().parse(raw, prepared().evidence)


def test_gate_rejects_non_verbatim_quote() -> None:
    raw = """{
      "claims": [{
        "text": "A snapshot is optional.",
        "citations": [{"evidence_id": "evidence-1", "quote": "snapshot is optional"}]
      }]
    }"""
    evidence = prepared().evidence
    decision = ClaimGate().evaluate(AnswerParser().parse(raw, evidence), evidence)

    assert decision.status is GateStatus.REFUSE
    assert "non-verbatim" in decision.reasons[0]

