import pytest

from search_agent.application.answering import AnswerFormatError, AnswerParser, ClaimGate
from search_agent.domain import GateStatus

from .fakes import prepared


def test_parser_keeps_synthesized_text_and_gate_accepts_verbatim_quote() -> None:
    raw = """{
      "answer": "A verified snapshot is required before execution. [1]",
      "citations": [
        {"marker": 1, "evidence_id": "evidence-1", "quote": "verified snapshot"}
      ]
    }"""
    evidence = prepared().evidence

    draft = AnswerParser().parse(raw, evidence)
    decision = ClaimGate().evaluate(draft, evidence)

    assert draft.text == "A verified snapshot is required before execution. [1]"
    assert draft.citations[0].marker == 1
    assert decision.status is GateStatus.PASS


def test_parser_rejects_unknown_evidence() -> None:
    raw = """{
      "answer": "Unsupported. [1]",
      "citations": [{"marker": 1, "evidence_id": "invented"}]
    }"""
    with pytest.raises(AnswerFormatError, match="unknown evidence"):
        AnswerParser().parse(raw, prepared().evidence)


def test_parser_rejects_marker_used_in_text_but_undefined() -> None:
    raw = """{
      "answer": "A snapshot is required. [1] It is restored quickly. [2]",
      "citations": [{"marker": 1, "evidence_id": "evidence-1"}]
    }"""
    with pytest.raises(AnswerFormatError, match="undefined citation markers"):
        AnswerParser().parse(raw, prepared().evidence)


def test_parser_rejects_citation_marker_missing_from_text() -> None:
    raw = """{
      "answer": "A snapshot is required. [1]",
      "citations": [
        {"marker": 1, "evidence_id": "evidence-1"},
        {"marker": 2, "evidence_id": "evidence-1"}
      ]
    }"""
    with pytest.raises(AnswerFormatError, match="not used in the answer"):
        AnswerParser().parse(raw, prepared().evidence)


def test_parser_rejects_duplicate_markers_and_bad_quotes() -> None:
    raw = """{
      "answer": "A snapshot is required. [1]",
      "citations": [
        {"marker": 1, "evidence_id": "evidence-1"},
        {"marker": 1, "evidence_id": "evidence-1"}
      ]
    }"""
    with pytest.raises(AnswerFormatError, match="unique"):
        AnswerParser().parse(raw, prepared().evidence)

    raw_blank_quote = """{
      "answer": "A snapshot is required. [1]",
      "citations": [{"marker": 1, "evidence_id": "evidence-1", "quote": "  "}]
    }"""
    with pytest.raises(AnswerFormatError, match="quote"):
        AnswerParser().parse(raw_blank_quote, prepared().evidence)


def test_gate_rejects_non_verbatim_quote() -> None:
    raw = """{
      "answer": "A snapshot is optional. [1]",
      "citations": [
        {"marker": 1, "evidence_id": "evidence-1", "quote": "snapshot is optional"}
      ]
    }"""
    evidence = prepared().evidence
    decision = ClaimGate().evaluate(AnswerParser().parse(raw, evidence), evidence)

    assert decision.status is GateStatus.REFUSE
    assert "non-verbatim" in decision.reasons[0]
