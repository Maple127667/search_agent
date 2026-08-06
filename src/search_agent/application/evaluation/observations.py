"""Serializable target output consumed by metric calculations."""

from __future__ import annotations

from dataclasses import dataclass, field

from search_agent.application.answering import AnswerStatus


@dataclass(frozen=True, slots=True)
class EvaluationObservation:
    retrieved_node_ids: tuple[str, ...]
    cited_node_ids: tuple[str, ...]
    answer_text: str
    answer_status: AnswerStatus
    citation_coverage: float
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    component_ms: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    error: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.citation_coverage <= 1.0:
            raise ValueError("citation_coverage must be between 0 and 1")
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts must be non-negative")
        if self.latency_ms < 0:
            raise ValueError("latency_ms must be non-negative")
        object.__setattr__(self, "retrieved_node_ids", tuple(self.retrieved_node_ids))
        object.__setattr__(self, "cited_node_ids", tuple(self.cited_node_ids))
        object.__setattr__(self, "component_ms", tuple(self.component_ms))

