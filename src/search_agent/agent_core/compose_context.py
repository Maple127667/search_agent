from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Callable

from ..retrieval import SearchHit


EvidencePreviewFn = Callable[[SearchHit, int], dict[str, Any]]


FILE_MIRROR_INSTRUCTION = (
    "This is the normalized Markdown mirror of the file. Use the text below as file-level evidence, "
    "not as a short chunk preview. If payload_text_truncated/text_truncated is true, it means this answer window "
    "contains an excerpt of an already-read mirror; do not request the same source_path again only for that reason."
)


@dataclass(frozen=True, slots=True)
class ComposeEvidenceOptions:
    intent: str = ""
    needs_cross_file_coverage: bool = False
    comparison_required: bool = False
    concrete_required: bool = False


def is_file_mirror_hit(hit: SearchHit) -> bool:
    return hit.span == "file_mirror" or hit.collector == "read_file_mirrors" or "file_mirror" in hit.tags


def compose_evidence_limit(hits: list[SearchHit], options: ComposeEvidenceOptions) -> int:
    if not hits:
        return 0
    source_count = len({hit.source_path for hit in hits if hit.source_path})
    intent = options.intent.casefold()
    if options.needs_cross_file_coverage:
        return min(len(hits), max(16, source_count * 2))
    if options.comparison_required:
        return min(len(hits), max(12, source_count * 3))
    if intent in {"summary", "count", "list"}:
        return min(len(hits), max(14, source_count * 2))
    if options.concrete_required:
        return min(len(hits), 12)
    return min(len(hits), 10)


def prioritize_file_mirrors_for_compose(hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
    if limit <= 0:
        return []
    file_mirrors = [hit for hit in hits if is_file_mirror_hit(hit)]
    others = [hit for hit in hits if hit not in file_mirrors]
    ordered: list[SearchHit] = []
    seen_sources: set[str] = set()
    for hit in file_mirrors:
        if hit.source_path in seen_sources:
            continue
        seen_sources.add(hit.source_path)
        ordered.append(hit)
        if len(ordered) >= limit:
            return ordered
    for hit in others:
        if len(ordered) >= limit:
            break
        if hit.source_path in seen_sources and len(ordered) >= max(3, limit // 2):
            continue
        ordered.append(hit)
    return ordered[:limit]


def compose_text_budget(selected: list[SearchHit], options: ComposeEvidenceOptions) -> int:
    mirror_count = sum(1 for hit in selected if is_file_mirror_hit(hit))
    intent = options.intent.casefold()
    if options.needs_cross_file_coverage or intent in {"summary", "count", "list"}:
        return min(220000, max(80000, mirror_count * 26000))
    if options.comparison_required:
        return min(180000, max(70000, mirror_count * 28000))
    if options.concrete_required:
        return min(140000, max(50000, mirror_count * 24000))
    return min(120000, max(46000, mirror_count * 22000))


def compose_hit_text_limit(
    hit: SearchHit,
    *,
    remaining_budget: int,
    selected_count: int,
    emitted_count: int,
) -> int:
    remaining_items = max(1, selected_count - emitted_count)
    if is_file_mirror_hit(hit):
        return min(60000, max(14000, remaining_budget // remaining_items))
    return min(3200, max(1400, remaining_budget // max(2, remaining_items + 2)))


def annotate_compose_evidence_item(item: dict[str, Any], hit: SearchHit) -> dict[str, Any]:
    if is_file_mirror_hit(hit):
        item["evidence_granularity"] = "file_mirror"
        item["instruction"] = FILE_MIRROR_INSTRUCTION
    else:
        item["evidence_granularity"] = "chunk_or_inspect"
    return item


def compose_local_evidence_payload(
    hits: list[SearchHit],
    options: ComposeEvidenceOptions,
    *,
    evidence_preview: EvidencePreviewFn,
) -> list[dict[str, Any]]:
    evidence_limit = compose_evidence_limit(hits, options)
    selected = prioritize_file_mirrors_for_compose(hits, limit=evidence_limit)
    payload: list[dict[str, Any]] = []
    remaining_budget = compose_text_budget(selected, options)
    for hit in selected:
        max_text = compose_hit_text_limit(
            hit,
            remaining_budget=remaining_budget,
            selected_count=len(selected),
            emitted_count=len(payload),
        )
        item = evidence_preview(hit, max_text)
        payload.append(annotate_compose_evidence_item(item, hit))
        remaining_budget = max(0, remaining_budget - len(str(item.get("text") or "")))
    return payload


__all__ = [
    "ComposeEvidenceOptions",
    "EvidencePreviewFn",
    "FILE_MIRROR_INSTRUCTION",
    "annotate_compose_evidence_item",
    "compose_evidence_limit",
    "compose_hit_text_limit",
    "compose_local_evidence_payload",
    "compose_text_budget",
    "is_file_mirror_hit",
    "prioritize_file_mirrors_for_compose",
]
