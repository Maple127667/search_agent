import pytest

from search_agent.domain import AnswerDraft, Citation, GateDecision, GateStatus


def test_answer_draft_exposes_cited_evidence_ids_deduplicated() -> None:
    draft = AnswerDraft(
        "Verified snapshots are required [1] and retained [2].",
        (
            Citation(1, "evidence-1", quote="verified snapshot"),
            Citation(2, "evidence-2"),
            Citation(3, "evidence-1"),
        ),
    )

    assert draft.cited_evidence_ids == ("evidence-1", "evidence-2")


def test_citation_marker_must_be_positive_integer() -> None:
    with pytest.raises(ValueError, match="marker"):
        Citation(0, "evidence-1")
    with pytest.raises(ValueError, match="marker"):
        Citation(True, "evidence-1")


def test_citation_quote_must_not_be_blank() -> None:
    with pytest.raises(ValueError, match="quote"):
        Citation(1, "evidence-1", quote="   ")


def test_answer_draft_rejects_duplicate_markers() -> None:
    with pytest.raises(ValueError, match="unique markers"):
        AnswerDraft(
            "Text [1] [1].",
            (Citation(1, "evidence-1"), Citation(1, "evidence-2")),
        )


def test_answer_draft_rejects_blank_text() -> None:
    with pytest.raises(ValueError, match="text"):
        AnswerDraft("   ", (Citation(1, "evidence-1"),))


def test_passing_gate_cannot_contain_failure_reasons() -> None:
    with pytest.raises(ValueError, match="passing"):
        GateDecision(GateStatus.PASS, coverage=1.0, reasons=("contradiction",))
