import pytest

from search_agent.domain import AnswerDraft, Citation, Claim, GateDecision, GateStatus


def test_answer_draft_reports_claim_level_citation_coverage() -> None:
    citation = Citation("citation-1", "evidence-1", quote="verified snapshot")
    supported = Claim("claim-1", "A snapshot is required.", (citation,))
    unsupported = Claim("claim-2", "It is retained forever.")
    opinion = Claim("claim-3", "This is a sensible default.", requires_citation=False)

    draft = AnswerDraft("Draft", (supported, unsupported, opinion))

    assert draft.citation_coverage == 0.5
    assert supported.is_supported is True
    assert unsupported.is_supported is False


def test_answer_without_citation_required_has_full_coverage() -> None:
    draft = AnswerDraft("Hello", (Claim("claim-1", "Hello", requires_citation=False),))
    assert draft.citation_coverage == 1.0


def test_passing_gate_cannot_contain_failure_reasons() -> None:
    with pytest.raises(ValueError, match="passing"):
        GateDecision(GateStatus.PASS, coverage=1.0, reasons=("contradiction",))


def test_claim_rejects_duplicate_citation_ids() -> None:
    first = Citation("citation-1", "evidence-1")
    second = Citation("citation-1", "evidence-2")
    with pytest.raises(ValueError, match="unique"):
        Claim("claim-1", "Claim", (first, second))

