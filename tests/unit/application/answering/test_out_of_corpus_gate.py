"""Characterization tests for out-of-corpus answers slipping the citation gate.

Golden benchmark 2026-08-20 (tests/golden): 3 of 4 unanswerable questions were
released as ANSWERED. The claim gate only verifies that cited evidence IDs
belong to the prepared set and that quotes are verbatim; it never checks that
the cited evidence actually supports the claim. These tests encode the desired
refusal behavior and are expected to fail until a semantic support check lands;
strict xfail turns into a loud failure once the fix makes them pass.
"""

import asyncio

import pytest

from search_agent.application.answering import (
    AnsweringService,
    AnswerParser,
    AnswerPromptBuilder,
    AnswerStatus,
    ClaimGate,
    GenerateAnswer,
)
from search_agent.application.evidence import (
    EvidenceDiagnostics,
    EvidenceReadiness,
    PreparedEvidence,
)
from search_agent.domain import Evidence, EvidenceView, Locator, Query, RetrievalRoute

from .fakes import ModelStub

QUESTION = "What is the real-time price of Aurora Coin today?"

EVIDENCE_TEXT = (
    "Adults should sleep 7 to 9 hours per night. "
    "Avoid screens for at least 1 hour before bedtime."
)


def prepared_unrelated() -> PreparedEvidence:
    """Ready evidence that shares no topic with the question."""
    evidence = Evidence(
        "evidence-1",
        EvidenceView(
            "node-1",
            EVIDENCE_TEXT,
            Locator(
                "source-1",
                "revision-1",
                "file:///examples/sleep-guide.md",
                section_path=("Sleep hygiene",),
                line_start=3,
                line_end=4,
            ),
        ),
        0.31,
        (RetrievalRoute.LEXICAL,),
    )
    return PreparedEvidence(EvidenceReadiness.READY, (evidence,), EvidenceDiagnostics(1), 1)


def service(model: ModelStub) -> AnsweringService:
    return AnsweringService(model, AnswerPromptBuilder(), AnswerParser(), ClaimGate())


@pytest.mark.xfail(
    reason="gate accepts citations by membership, without semantic support",
    strict=True,
)
def test_null_quote_citation_to_unrelated_evidence_must_not_be_released() -> None:
    payload = (
        '{"claims": [{"text": "Aurora Coin trades near 42 credits right now.",'
        ' "citations": [{"evidence_id": "evidence-1", "quote": null}]}]}'
    )
    command = GenerateAnswer(Query("q1", QUESTION), prepared_unrelated())

    result = asyncio.run(service(ModelStub((payload,))).generate(command))

    assert result.status is AnswerStatus.NEED_MORE_EVIDENCE


@pytest.mark.xfail(
    reason="a verbatim quote from unrelated evidence still proves nothing",
    strict=True,
)
def test_verbatim_quote_from_unrelated_evidence_must_not_be_released() -> None:
    payload = (
        '{"claims": [{"text": "Aurora Coin trades near 42 credits right now.",'
        ' "citations": [{"evidence_id": "evidence-1",'
        ' "quote": "Adults should sleep 7 to 9 hours per night."}]}]}'
    )
    command = GenerateAnswer(Query("q1", QUESTION), prepared_unrelated())

    result = asyncio.run(service(ModelStub((payload,))).generate(command))

    assert result.status is AnswerStatus.NEED_MORE_EVIDENCE
