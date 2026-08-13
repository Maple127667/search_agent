from __future__ import annotations

from search_agent.application.evidence import (
    EvidenceDiagnostics,
    EvidenceReadiness,
    PreparedEvidence,
)
from search_agent.domain import Evidence, EvidenceView, Locator, RetrievalRoute
from search_agent.ports import ModelProtocolError, ModelRequest, ModelResponse, TokenUsage


def prepared(readiness: EvidenceReadiness = EvidenceReadiness.READY) -> PreparedEvidence:
    evidence = Evidence(
        "evidence-1",
        EvidenceView(
            "node-1",
            "Recovery requires a verified snapshot before execution.",
            Locator(
                "source-1",
                "revision-1",
                "file:///examples/recovery-guide.md",
                section_path=("Recovery",),
                line_start=8,
                line_end=9,
            ),
        ),
        0.9,
        (RetrievalRoute.LEXICAL,),
    )
    values = (evidence,) if readiness is EvidenceReadiness.READY else ()
    return PreparedEvidence(readiness, values, EvidenceDiagnostics(len(values)), len(values))


class ModelStub:
    model_id = "answer-test"

    def __init__(self, responses: tuple[str, ...]) -> None:
        self.responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(
            self.responses.pop(0),
            self.model_id,
            TokenUsage(input_tokens=10, output_tokens=5),
        )


class ProtocolErrorStub:
    """Model stub that raises ``ModelProtocolError`` on selected calls.

    ``error_on_calls`` is a set of 1-based attempt numbers that should raise.
    All other calls delegate to ``fallback`` for a normal response.
    """

    model_id = "answer-test"

    def __init__(
        self,
        fallback: ModelStub,
        *,
        error_on_calls: frozenset[int],
    ) -> None:
        self._fallback = fallback
        self._error_on_calls = error_on_calls
        self.requests: list[ModelRequest] = []

    @property
    def fallback_requests(self) -> list[ModelRequest]:
        return self._fallback.requests

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        attempt = len(self.requests)
        if attempt in self._error_on_calls:
            raise ModelProtocolError("chat response message contains no text")
        return await self._fallback.complete(request)

