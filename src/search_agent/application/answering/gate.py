"""Local claim coverage and verbatim quote validation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from search_agent.domain import AnswerDraft, Evidence, GateDecision, GateStatus

_SPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class AnswerPolicy:
    minimum_citation_coverage: float = 1.0
    max_claims: int = 12
    max_repair_attempts: int = 1

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_citation_coverage <= 1.0:
            raise ValueError("minimum_citation_coverage must be between 0 and 1")
        if self.max_claims < 1:
            raise ValueError("max_claims must be positive")
        if self.max_repair_attempts < 0:
            raise ValueError("max_repair_attempts must be non-negative")


class ClaimGate:
    def __init__(self, policy: AnswerPolicy | None = None) -> None:
        self.policy = policy or AnswerPolicy()

    def evaluate(self, draft: AnswerDraft, evidence: tuple[Evidence, ...]) -> GateDecision:
        reasons: list[str] = []
        if len(draft.claims) > self.policy.max_claims:
            reasons.append("answer contains too many claims")
        by_id = {item.evidence_id: item for item in evidence}
        for claim in draft.claims:
            for citation in claim.citations:
                item = by_id.get(citation.evidence_id)
                if item is None:
                    reasons.append(f"claim {claim.claim_id} cites unknown evidence")
                    continue
                if citation.quote is not None and not self._contains_quote(
                    item.view.text, citation.quote
                ):
                    reasons.append(f"claim {claim.claim_id} contains a non-verbatim quote")
        coverage = draft.citation_coverage
        if coverage < self.policy.minimum_citation_coverage:
            reasons.append("one or more factual claims have no citation")
        if not reasons:
            return GateDecision(GateStatus.PASS, coverage)
        quote_failure = any("non-verbatim" in reason for reason in reasons)
        status = GateStatus.REFUSE if quote_failure else GateStatus.NEED_MORE_EVIDENCE
        return GateDecision(status, coverage, tuple(reasons))

    @staticmethod
    def _contains_quote(evidence: str, quote: str) -> bool:
        normalized_evidence = _SPACE.sub(" ", evidence).strip().casefold()
        normalized_quote = _SPACE.sub(" ", quote).strip().casefold()
        return bool(normalized_quote) and normalized_quote in normalized_evidence

