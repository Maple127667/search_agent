"""Safe answer result returned to interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from search_agent.domain import AnswerDraft, GateDecision
from search_agent.ports import TokenUsage


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    NEED_MORE_EVIDENCE = "need_more_evidence"
    REFUSED = "refused"


@dataclass(frozen=True, slots=True)
class AnswerResult:
    status: AnswerStatus
    text: str
    gate: GateDecision
    draft: AnswerDraft | None = None
    model_id: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    attempts: int = 0

