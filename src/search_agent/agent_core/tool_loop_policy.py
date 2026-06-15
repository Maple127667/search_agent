from __future__ import annotations

from typing import Any


def supplement_round_limit(coverage: dict[str, Any], analysis: dict[str, Any]) -> int:
    missing_count = len(_string_list(coverage.get("missing_sources")))
    mode = str(analysis.get("coverage_mode") or "").casefold()
    intent = str(analysis.get("intent") or "").casefold()
    if missing_count >= 12 or mode == "cross_file":
        return 6
    if missing_count >= 6 or intent in {"summary", "count", "list"}:
        return 5
    if missing_count >= 2 or mode == "comparison":
        return 4
    return 3


def agent_tool_round_limit(*, stage: str, coverage: dict[str, Any], analysis: dict[str, Any]) -> int:
    mode = str(analysis.get("coverage_mode") or "").casefold()
    intent = str(analysis.get("intent") or "").casefold()
    missing_count = len(_string_list(coverage.get("missing_sources")))
    if mode == "cross_file" or missing_count >= 12:
        return 6
    if intent in {"summary", "count", "list"} or missing_count >= 6:
        return 5
    if stage == "compose":
        return 4
    return 4


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


__all__ = ["agent_tool_round_limit", "supplement_round_limit"]
