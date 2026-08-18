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
from search_agent.application.evidence import EvidenceReadiness
from search_agent.domain import GateStatus, Query
from search_agent.ports import ModelTransportError

from .fakes import ModelStub, ProtocolErrorStub, prepared

VALID = """{
  "answer": "A verified snapshot is required. [1]",
  "citations": [
    {"marker": 1, "evidence_id": "evidence-1", "quote": "verified snapshot"}
  ]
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


def test_system_prompt_embeds_json_schema_field_names() -> None:
    """Bug 4 regression: when structured_output is json_object the schema is not
    sent as response_format, so the prompt itself must teach the model the
    exact field names the parser expects."""
    model = ModelStub((VALID,))
    command = GenerateAnswer(Query("q1", "Recovery?"), prepared())
    asyncio.run(service(model).generate(command))

    system_message = model.requests[0].messages[0].content
    assert '"answer"' in system_message
    assert '"citations"' in system_message
    assert '"marker"' in system_message
    assert '"evidence_id"' in system_message
    assert '"quote"' in system_message
    assert model.requests[0].max_output_tokens == 8_192


def test_invalid_first_output_is_repaired_once() -> None:
    invalid = (
        '{"answer":"Unsupported. [1]","citations":['
        '{"marker":1,"evidence_id":"invented"}]}'
    )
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


def test_empty_model_response_is_repaired_not_raised() -> None:
    """Bug 3 regression: ``ModelProtocolError`` must enter the repair loop,
    not bubble to the caller as an HTTP 502."""
    fallback = ModelStub((VALID,))
    model = ProtocolErrorStub(fallback, error_on_calls=frozenset({1}))

    command = GenerateAnswer(Query("q1", "Recovery?"), prepared())
    result = asyncio.run(service(model).generate(command))

    assert result.status is AnswerStatus.ANSWERED
    assert result.attempts == 2
    assert len(model.requests) == 2
    assert "repair" in model.requests[1].messages[1].content


def test_repeated_empty_model_response_is_safely_refused() -> None:
    """Bug 3 regression: when every attempt returns an empty response,
    the service must refuse gracefully instead of raising."""
    fallback = ModelStub(())
    model = ProtocolErrorStub(
        fallback, error_on_calls=frozenset({1, 2})
    )

    command = GenerateAnswer(Query("q1", "Recovery?"), prepared())
    result = asyncio.run(service(model).generate(command))

    assert result.status is AnswerStatus.REFUSED
    assert result.attempts == 2
    assert result.gate.status is GateStatus.REFUSE


def test_transport_failure_is_not_repeated_as_format_repair() -> None:
    class UnavailableModel:
        model_id = "unavailable"

        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, request):
            self.calls += 1
            raise ModelTransportError("model endpoint HTTP 502", status_code=502)

    model = UnavailableModel()
    command = GenerateAnswer(Query("q1", "Recovery?"), prepared())

    with pytest.raises(ModelTransportError, match="502"):
        asyncio.run(service(model).generate(command))
    assert model.calls == 1
