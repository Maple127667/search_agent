import asyncio

from search_agent.application.answering import (
    AnsweringService,
    AnswerParser,
    AnswerPromptBuilder,
    AnswerStatus,
    ClaimGate,
    GenerateAnswer,
)
from search_agent.application.evidence import EvidenceReadiness
from search_agent.domain import GateStatus, Query

from .fakes import ModelStub, prepared

VALID = """{
  "claims": [{
    "text": "A verified snapshot is required.",
    "citations": [{"evidence_id": "evidence-1", "quote": "verified snapshot"}]
  }]
}"""


def service(model: ModelStub) -> AnsweringService:
    return AnsweringService(model, AnswerPromptBuilder(), AnswerParser(), ClaimGate())


def test_valid_answer_is_released_with_usage_and_locator_in_prompt() -> None:
    model = ModelStub((VALID,))
    command = GenerateAnswer(Query("q1", "Recovery?"), prepared())
    result = asyncio.run(service(model).generate(command))

    assert result.status is AnswerStatus.ANSWERED
    assert result.gate.status is GateStatus.PASS
    assert result.text.endswith("[1]")
    assert result.usage.total_tokens == 15
    assert "file:///examples/recovery-guide.md" in model.requests[0].messages[1].content


def test_invalid_first_output_is_repaired_once() -> None:
    invalid = '{"claims":[{"text":"Claim","citations":[{"evidence_id":"invented"}]}]}'
    model = ModelStub((invalid, VALID))

    command = GenerateAnswer(Query("q1", "Recovery?"), prepared())
    result = asyncio.run(service(model).generate(command))

    assert result.status is AnswerStatus.ANSWERED
    assert result.attempts == 2
    assert result.usage.total_tokens == 30
    assert "repair" in model.requests[1].messages[1].content


def test_repeated_invalid_output_is_safely_refused() -> None:
    model = ModelStub(("not-json", "still-not-json"))

    command = GenerateAnswer(Query("q1", "Recovery?"), prepared())
    result = asyncio.run(service(model).generate(command))

    assert result.status is AnswerStatus.REFUSED
    assert result.attempts == 2
    assert result.gate.status is GateStatus.REFUSE


def test_insufficient_evidence_never_calls_model() -> None:
    model = ModelStub(())
    command = GenerateAnswer(
        Query("q1", "Recovery?"), prepared(EvidenceReadiness.INSUFFICIENT)
    )

    result = asyncio.run(service(model).generate(command))

    assert result.status is AnswerStatus.NEED_MORE_EVIDENCE
    assert model.requests == []
