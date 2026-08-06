"""Claims, citations, and the evidence gate applied before an answer is released."""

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
    citation_id: str
    evidence_id: str
    quote: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "citation_id", require_non_blank(self.citation_id, "citation_id")
        )
        object.__setattr__(
            self, "evidence_id", require_non_blank(self.evidence_id, "evidence_id")
        )
        if self.quote is not None:
            object.__setattr__(self, "quote", require_non_blank(self.quote, "quote"))


@dataclass(frozen=True, slots=True)
class Claim:
    claim_id: str
    text: str
    citations: tuple[Citation, ...] = field(default_factory=tuple)
    requires_citation: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim_id", require_non_blank(self.claim_id, "claim_id"))
        object.__setattr__(self, "text", require_non_blank(self.text, "text"))
        object.__setattr__(self, "citations", tuple(self.citations))
        citation_ids = [citation.citation_id for citation in self.citations]
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("claim citations must have unique identifiers")

    @property
    def is_supported(self) -> bool:
        return not self.requires_citation or bool(self.citations)


@dataclass(frozen=True, slots=True)
class AnswerDraft:
    text: str
    claims: tuple[Claim, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", require_non_blank(self.text, "text"))
        object.__setattr__(self, "claims", tuple(self.claims))
        claim_ids = [claim.claim_id for claim in self.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("answer claims must have unique identifiers")

    @property
    def citation_coverage(self) -> float:
        citation_required = [claim for claim in self.claims if claim.requires_citation]
        if not citation_required:
            return 1.0
        supported = sum(claim.is_supported for claim in citation_required)
        return supported / len(citation_required)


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

