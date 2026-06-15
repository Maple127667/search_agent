from __future__ import annotations

from pathlib import Path
from typing import Callable
import re

from ..retrieval import SearchHit


def local_evidence_route_probe(
    root: Path,
    message: str,
    *,
    index_filename: str,
    focus_terms: list[str],
    fallback_terms: list[str],
    retrieve_fn: Callable[[Path, str, int], list[SearchHit]],
    term_in_text: Callable[[str, str], bool],
    fuzzy_relevance: Callable[[list[str], str], float],
    dedupe_terms: Callable[[list[str], int], list[str]],
) -> dict[str, object]:
    index_path = root / index_filename
    if not index_path.is_file():
        return {"should_answer": False, "reason": "index_missing"}
    terms = focus_terms or fallback_terms
    symbol_terms = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", message)
    if not terms and not symbol_terms:
        return {"should_answer": False, "reason": "message_has_too_little_retrieval_signal"}
    try:
        probe_query = " ".join(terms) if terms else message
        hits = retrieve_fn(root, probe_query, 5)
    except Exception as exc:
        return {"should_answer": False, "reason": "retrieve_failed", "error": str(exc)[:160]}
    if not hits:
        return {"should_answer": False, "reason": "no_local_hits"}
    scored: list[dict[str, object]] = []
    for hit in hits[:5]:
        haystack = " ".join(
            [
                hit.source_path,
                hit.normalized_path,
                hit.summary,
                " ".join(hit.tags),
                hit.text[:1200],
            ]
        )
        focus_hits = [term for term in terms if term_in_text(term, haystack)]
        symbol_hits = [term for term in symbol_terms if term_in_text(term, haystack)]
        focus_ratio = len(focus_hits) / max(len(terms), 1) if terms else 0.0
        relevance = fuzzy_relevance([*terms, *symbol_terms], haystack)
        evidence_boost = 18 if hit.evidence_type in {"runtime_code", "config", "test", "doc"} else 8
        confidence = min(
            100.0,
            relevance * 0.75
            + focus_ratio * 36
            + len(symbol_hits) * 14
            + min(float(hit.score or 0), 100.0) * 0.12
            + evidence_boost,
        )
        scored.append(
            {
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "confidence": round(confidence, 1),
                "matched_terms": dedupe_terms([*focus_hits, *symbol_hits], 8),
            }
        )
    best = max((float(item.get("confidence") or 0) for item in scored), default=0.0)
    strong = [
        item
        for item in scored
        if float(item.get("confidence") or 0) >= 62
        and len(item.get("matched_terms") if isinstance(item.get("matched_terms"), list) else []) >= max(1, min(3, len(terms) // 4 if terms else 1))
    ]
    return {
        "should_answer": bool(strong),
        "reason": "local_evidence_probe_strong_match" if strong else "local_evidence_probe_weak_or_noisy",
        "best_confidence": round(best, 1),
        "top": scored[:3],
    }


__all__ = ["local_evidence_route_probe"]
