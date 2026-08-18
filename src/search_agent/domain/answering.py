"""Citations and the evidence gate applied before an answer is released."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from ._validation import require_non_blank, require_ratio


class GateStatus(StrEnum):
    PASS = "pass"
    NEED_MORE_EVIDENCE = "need_more_evidence"
    REFUSE = "refuse"


@dataclass(frozen=True, slots=True)
class Citation:
    """One inline ``[marker]`` reference inside an answer draft."""

    marker: int
    evidence_id: str
    quote: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.marker, int) or isinstance(self.marker, bool):
            raise ValueError("marker must be an integer")
        if self.marker < 1:
            raise ValueError("marker must be a positive integer")
        object.__setattr__(
            self, "evidence_id", require_non_blank(self.evidence_id, "evidence_id")
        )
        if self.quote is not None:
            object.__setattr__(self, "quote", require_non_blank(self.quote, "quote"))


@dataclass(frozen=True, slots=True)
class AnswerDraft:
    """A synthesized answer whose inline markers are backed by citations."""

    text: str
    citations: tuple[Citation, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", require_non_blank(self.text, "text"))
        object.__setattr__(self, "citations", tuple(self.citations))
        markers = [citation.marker for citation in self.citations]
        if len(markers) != len(set(markers)):
            raise ValueError("answer citations must have unique markers")

    @property
    def cited_evidence_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(citation.evidence_id for citation in self.citations))


@dataclass(frozen=True, slots=True)
class GateDecision:
    status: GateStatus
    coverage: float
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        require_ratio(self.coverage, "coverage")
        object.__setattr__(
            self,
            "reasons",
            tuple(require_non_blank(reason, "reason") for reason in self.reasons),
        )
        if self.status is GateStatus.PASS and self.reasons:
            raise ValueError("a passing gate decision cannot contain failure reasons")

