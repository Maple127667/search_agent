from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from pathlib import Path
import re

from ..retrieval import SearchHit


@dataclass(frozen=True, slots=True)
class ReadOnlyValidationSignals:
    intent: str = ""
    asks_code_snippet: bool = False
    asks_reference_location: bool = False
    asks_concrete_value: bool = False
    asks_definition_location: bool = False


def evidence_ref(hit: SearchHit) -> dict[str, Any]:
    return {
        "source_path": hit.source_path,
        "span": hit.span,
        "evidence_type": hit.evidence_type,
        "score": hit.score,
        "summary": hit.summary,
    }


def numeric_values_by_source(hits: list[SearchHit]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for hit in hits:
        text = " ".join([hit.summary, hit.text[:1200]])
        for match in re.finditer(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?:\s*(Nm|nm|%|ms|s|MB|GB|个|周|份|条))?", text):
            value = match.group(1)
            unit = match.group(2) or ""
            key = (hit.source_path, f"{value}{unit}")
            if key in seen:
                continue
            seen.add(key)
            result.append(
                {
                    "value": value,
                    "unit": unit,
                    "source_path": hit.source_path,
                    "evidence_type": hit.evidence_type,
                }
            )
    return result


def verify_evidence(question: str, hits: list[SearchHit], *, comparison_required: bool) -> dict[str, Any]:
    authoritative_types = {"runtime_code", "test", "config", "memory"}
    authoritative = [hit for hit in hits if hit.evidence_type in authoritative_types]
    secondary = [hit for hit in hits if hit.evidence_type not in authoritative_types]
    evidence_types = sorted({hit.evidence_type for hit in hits})
    conflict_signals: list[str] = []
    numeric_values = numeric_values_by_source(hits[:8])
    distinct_numbers = sorted({value["value"] for value in numeric_values})
    asks_choice = any(marker in question.casefold() for marker in ("还是", "或者", "or", "which", "真实", "actual", "correct"))
    if len(distinct_numbers) >= 2 and asks_choice:
        conflict_signals.append("numeric_disagreement")
    if comparison_required and len({hit.source_path for hit in hits}) >= 2:
        conflict_signals.append("comparison_requested")
    if authoritative and secondary and any(hit.evidence_type == "doc" for hit in secondary):
        conflict_signals.append("authoritative_evidence_preferred_over_docs")
    if not hits:
        sufficiency = "none"
    elif authoritative or len(hits) >= 2:
        sufficiency = "supported"
    else:
        sufficiency = "weak"
    return {
        "sufficiency": sufficiency,
        "evidence_types": evidence_types,
        "authoritative_sources": [evidence_ref(hit) for hit in authoritative[:6]],
        "secondary_sources": [evidence_ref(hit) for hit in secondary[:6]],
        "conflict_signals": conflict_signals,
        "numeric_values": numeric_values[:12],
        "policy": "Treat runtime code, tests, config, and memory as stronger evidence than stale or generic docs; report conflicts instead of hiding them.",
    }


def read_evidence_limit(
    hits: list[SearchHit],
    *,
    requested_limit: int,
    needs_cross_file_coverage: bool,
    comparison_required: bool,
) -> int:
    if not hits:
        return 0
    if needs_cross_file_coverage:
        return min(len(hits), max(12, requested_limit, len({hit.source_path for hit in hits}) * 2))
    if comparison_required:
        return min(len(hits), max(8, requested_limit))
    return min(len(hits), max(4, min(requested_limit, 8)))


def read_only_validation_terms(
    analysis: dict[str, Any],
    keyword_terms: list[str],
    hits: list[SearchHit],
    *,
    limit: int = 8,
) -> list[str]:
    values = [
        str(analysis.get("subject") or ""),
        *keyword_terms,
        *[Path(hit.source_path).stem for hit in hits[:3]],
    ]
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).split()).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]


def should_run_read_only_validation(
    hits: list[SearchHit],
    project_map: dict[str, Any],
    signals: ReadOnlyValidationSignals,
) -> bool:
    if not hits:
        return False
    evidence_types = {hit.evidence_type for hit in hits}
    project_types = {
        str(item.get("evidence_type") or "")
        for item in project_map.get("evidence_types", [])
        if isinstance(item, dict)
    }
    return (
        signals.asks_code_snippet
        or signals.asks_reference_location
        or signals.asks_concrete_value
        or signals.intent in {"count", "list"}
        or bool(evidence_types.intersection({"runtime_code", "test", "config"}))
        or bool(project_types.intersection({"runtime_code", "test", "config"}) and signals.asks_definition_location)
    )


def evidence_preview(hit: SearchHit, *, max_text: int = 700) -> dict[str, Any]:
    text = hit.text[:max_text]
    truncated = len(hit.text) > max_text
    return {
        "chunk_id": hit.chunk_id,
        "source_path": hit.source_path,
        "normalized_path": hit.normalized_path,
        "span": hit.span,
        "evidence_type": hit.evidence_type,
        "score": hit.score,
        "summary": hit.summary,
        "text": text,
        "text_truncated": truncated,
        "payload_text_truncated": truncated,
        "payload_text_chars": len(text),
        "full_text_chars": len(hit.text),
        "tags": hit.tags,
        "collector": hit.collector,
        "collector_score": hit.collector_score,
        "collector_notes": hit.collector_notes,
    }


def hits_result(hits: list[SearchHit], *, limit: int = 5) -> dict[str, Any]:
    return {
        "count": len(hits),
        "hits": [
            {
                "chunk_id": hit.chunk_id,
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "score": hit.score,
                "summary": hit.summary,
            }
            for hit in hits[:limit]
        ],
    }


def web_result_preview(item: Any, *, max_text: int = 500) -> dict[str, Any]:
    if isinstance(item, dict):
        title = str(item.get("title") or "")
        url = str(item.get("url") or "")
        snippet = str(item.get("snippet") or "")
    else:
        title = str(getattr(item, "title", ""))
        url = str(getattr(item, "url", ""))
        snippet = str(getattr(item, "snippet", ""))
    return {
        "title": title,
        "url": url,
        "snippet": snippet[:max_text],
    }


__all__ = [
    "ReadOnlyValidationSignals",
    "evidence_preview",
    "evidence_ref",
    "hits_result",
    "numeric_values_by_source",
    "read_evidence_limit",
    "read_only_validation_terms",
    "should_run_read_only_validation",
    "verify_evidence",
    "web_result_preview",
]
