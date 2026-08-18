"""Relevance, redundancy, and source-diversity constrained evidence selection."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.application.retrieval import FusedCandidate

from .results import ScoredCandidate
from .similarity import jaccard_similarity, normalize_text


@dataclass(frozen=True, slots=True)
class EvidencePolicy:
    minimum_score: float = 0.12
    near_duplicate_threshold: float = 0.86
    max_per_source: int = 3
    redundancy_penalty: float = 0.2
    new_source_bonus: float = 0.05
    minimum_evidence: int = 1
    drop_title_only: bool = True

    def __post_init__(self) -> None:
        for field_name in (
            "minimum_score",
            "near_duplicate_threshold",
            "redundancy_penalty",
            "new_source_bonus",
        ):
            if not 0.0 <= getattr(self, field_name) <= 1.0:
                raise ValueError(f"{field_name} must be between 0 and 1")
        if self.max_per_source < 1:
            raise ValueError("max_per_source must be positive")
        if self.minimum_evidence < 1:
            raise ValueError("minimum_evidence must be positive")


@dataclass(frozen=True, slots=True)
class SelectionResult:
    selected: tuple[ScoredCandidate, ...]
    below_threshold: int
    exact_duplicates: int
    near_duplicates: int
    source_limited: int


class EvidenceSelector:
    def __init__(self, policy: EvidencePolicy | None = None) -> None:
        self.policy = policy or EvidencePolicy()

    def select(
        self, candidates: tuple[ScoredCandidate, ...], limit: int
    ) -> SelectionResult:
        below = sum(item.relevance < self.policy.minimum_score for item in candidates)
        eligible = [item for item in candidates if item.relevance >= self.policy.minimum_score]
        if self.policy.drop_title_only:
            # Heading nodes whose whole text equals their title match BM25 strongly
            # (title weighting) but carry no answer content beyond the title itself.
            kept = [
                item
                for item in eligible
                if not _is_title_only(item.fused.view.text, item.fused.view.title)
            ]
            below += len(eligible) - len(kept)
            eligible = kept
        exact = 0
        unique: dict[str, ScoredCandidate] = {}
        for item in eligible:
            key = normalize_text(self._fused(item).view.text)
            current = unique.get(key)
            if current is None or item.relevance > current.relevance:
                if current is not None:
                    exact += 1
                unique[key] = item
            else:
                exact += 1

        remaining = list(unique.values())
        selected: list[ScoredCandidate] = []
        source_counts: dict[str, int] = {}
        near = 0
        source_limited = 0
        while remaining and len(selected) < limit:
            utilities: list[tuple[float, str, ScoredCandidate, float]] = []
            for item in remaining:
                fused = self._fused(item)
                source_id = fused.view.locator.source_id
                if source_counts.get(source_id, 0) >= self.policy.max_per_source:
                    continue
                redundancy = max(
                    (
                        jaccard_similarity(fused.view.text, self._fused(other).view.text)
                        for other in selected
                    ),
                    default=0.0,
                )
                bonus = self.policy.new_source_bonus if source_id not in source_counts else 0.0
                utility = item.relevance - self.policy.redundancy_penalty * redundancy + bonus
                utilities.append((utility, fused.view.node_id, item, redundancy))
            if not utilities:
                source_limited += len(remaining)
                break
            _, _, best, redundancy = max(utilities, key=lambda value: (value[0], value[1]))
            remaining.remove(best)
            if redundancy >= self.policy.near_duplicate_threshold:
                near += 1
                continue
            selected.append(best)
            source_id = self._fused(best).view.locator.source_id
            source_counts[source_id] = source_counts.get(source_id, 0) + 1
        return SelectionResult(tuple(selected), below, exact, near, source_limited)

    @staticmethod
    def _fused(candidate: ScoredCandidate) -> FusedCandidate:
        return candidate.fused


def _is_title_only(text: str, title: str | None) -> bool:
    if not title:
        return False
    return normalize_text(text) == normalize_text(title)
