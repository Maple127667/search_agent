from __future__ import annotations

from search_agent.application.evidence import (
    EvidenceDiagnostics,
    EvidenceReadiness,
    PreparedEvidence,
)
from search_agent.domain import Evidence, EvidenceView, Locator, RetrievalRoute
from search_agent.ports import ModelRequest, ModelResponse, TokenUsage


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

