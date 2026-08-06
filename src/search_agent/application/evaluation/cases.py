"""Synthetic or curated evaluation case definitions."""

from __future__ import annotations

from dataclasses import dataclass, field

from search_agent.domain import Query


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    case_id: str
    query: Query
    relevant_node_ids: tuple[str, ...]
    expected_answer_terms: tuple[str, ...] = field(default_factory=tuple)
    should_answer: bool = True
    latency_budget_ms: float = 2_500.0
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        case_id = self.case_id.strip()
        if not case_id:
            raise ValueError("case_id must not be blank")
        if self.latency_budget_ms <= 0:
            raise ValueError("latency_budget_ms must be positive")
        relevant = tuple(dict.fromkeys(self.relevant_node_ids))
        if self.should_answer and not relevant:
            raise ValueError("answerable cases require relevant nodes")
        object.__setattr__(self, "case_id", case_id)
        object.__setattr__(self, "relevant_node_ids", relevant)
        object.__setattr__(
            self,
            "expected_answer_terms",
            tuple(term.strip() for term in self.expected_answer_terms if term.strip()),
        )
        object.__setattr__(self, "tags", tuple(dict.fromkeys(self.tags)))


@dataclass(frozen=True, slots=True)
class EvaluationSuite:
    suite_id: str
    cases: tuple[EvaluationCase, ...]

    def __post_init__(self) -> None:
        suite_id = self.suite_id.strip()
        if not suite_id:
            raise ValueError("suite_id must not be blank")
        object.__setattr__(self, "suite_id", suite_id)
        object.__setattr__(self, "cases", tuple(self.cases))
        if not self.cases:
            raise ValueError("evaluation suite requires at least one case")
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("evaluation case identifiers must be unique")

