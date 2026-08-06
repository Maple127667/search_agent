"""Strict JSON loader for version-controlled evaluation suites."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from search_agent.application.evaluation import EvaluationCase, EvaluationSuite
from search_agent.domain import Query, QueryIntent


def load_evaluation_suite(path: str | Path) -> EvaluationSuite:
    suite_path = Path(path)
    try:
        value = json.loads(suite_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not load evaluation suite: {error}") from error
    root = _mapping(value, "suite")
    raw_cases = root.get("cases")
    if not isinstance(raw_cases, list):
        raise TypeError("evaluation suite cases must be an array")
    cases = tuple(_case(item) for item in raw_cases)
    return EvaluationSuite(_string(root, "suite_id"), cases)


def _case(value: object) -> EvaluationCase:
    raw = _mapping(value, "evaluation case")
    case_id = _string(raw, "case_id")
    history = _string_tuple(raw.get("history", []), "history")
    expected_terms = _string_tuple(raw.get("expected_answer_terms", []), "expected_answer_terms")
    tags = _string_tuple(raw.get("tags", []), "tags")
    relevant = _string_tuple(raw.get("relevant_node_ids", []), "relevant_node_ids")
    should_answer = raw.get("should_answer", True)
    if not isinstance(should_answer, bool):
        raise TypeError("should_answer must be a boolean")
    latency = raw.get("latency_budget_ms", 2_500.0)
    if not isinstance(latency, (int, float)) or isinstance(latency, bool):
        raise TypeError("latency_budget_ms must be numeric")
    return EvaluationCase(
        case_id=case_id,
        query=Query(
            f"eval-{case_id}",
            _string(raw, "question"),
            QueryIntent(_optional_string(raw, "intent", QueryIntent.LOOKUP.value)),
            conversation_turns=history,
        ),
        relevant_node_ids=relevant,
        expected_answer_terms=expected_terms,
        should_answer=should_answer,
        latency_budget_ms=float(latency),
        tags=tags,
    )


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return value


def _string(value: Mapping[str, object], key: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise TypeError(f"{key} must be a non-blank string")
    return item.strip()


def _optional_string(value: Mapping[str, object], key: str, default: str) -> str:
    return default if key not in value else _string(value, key)


def _string_tuple(value: object, key: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"{key} must be an array of strings")
    return tuple(value)
