from __future__ import annotations

from pathlib import Path
from typing import Any
import re
import sqlite3

from .query_planning import (
    MAX_RETRIEVAL_QUERY_CHARS,
    cjk_overlap_ratio,
    dedupe_queries,
    is_low_signal_cjk_query_term,
    looks_like_path_query,
    path_query_label,
    retrieval_query_terms,
    string_list,
    term_in_text,
)


def dynamic_focus_terms(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    project_map: dict[str, Any],
    *,
    index_filename: str,
    allow_wide_terms: bool = False,
    english_stopwords: set[str] | frozenset[str] | None = None,
) -> list[str]:
    db_path = root / index_filename
    if not db_path.is_file():
        return []
    candidates = dynamic_focus_candidates(
        question,
        analysis,
        project_map,
        english_stopwords=english_stopwords,
    )
    if not candidates:
        return []
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        file_count = max(1, int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]))
        effective_allow_wide_terms = (
            file_count <= 12
            or allow_wide_terms
            or str(analysis.get("intent") or "").casefold() in {"count", "list", "summary"}
        )
        scored: list[dict[str, Any]] = []
        for term in candidates[:24]:
            stats = metadata_focus_stats(conn, term, limit=50)
            source_count = int(stats.get("source_count") or 0)
            if source_count <= 0:
                continue
            if (
                re.fullmatch(r"[\u4e00-\u9fff]{2,3}", term)
                and not effective_allow_wide_terms
                and source_count > 3
            ):
                continue
            ratio = source_count / file_count
            table_score = (
                min(int(stats.get("tag_count") or 0), 6) * 7
                + min(int(stats.get("symbol_count") or 0), 6) * 6
                + min(int(stats.get("file_count") or 0), 10) * 4
            )
            score = term_specificity_score(term) + table_score + max(0.0, 34.0 * (1.0 - min(ratio, 1.0)))
            if ratio > 0.35 and not effective_allow_wide_terms:
                score *= 0.55
            if looks_like_path_query(term):
                score *= 0.7
            scored.append(
                {
                    "term": term,
                    "score": score,
                    "source_count": source_count,
                    "ratio": ratio,
                    "sources": string_list(stats.get("sources")),
                }
            )
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()
    filtered = [
        item
        for item in scored
        if float(item.get("score") or 0) >= 26
        and (effective_allow_wide_terms or float(item.get("ratio") or 1.0) <= 0.7)
    ]
    filtered.sort(
        key=lambda item: (
            float(item.get("score") or 0),
            -int(item.get("source_count") or 0),
            len(str(item.get("term") or "")),
        ),
        reverse=True,
    )
    return dedupe_queries([str(item.get("term") or "") for item in filtered], limit=8)


def dynamic_focus_candidates(
    question: str,
    analysis: dict[str, Any],
    project_map: dict[str, Any],
    *,
    english_stopwords: set[str] | frozenset[str] | None = None,
) -> list[str]:
    candidates: list[str] = []
    candidates.extend(cjk_entity_candidates(question))
    candidates.extend(fallback_focus_terms(question, english_stopwords=english_stopwords))
    subject = str(analysis.get("subject") or "")
    candidates.extend(cjk_entity_candidates(subject))
    candidates.extend(_retrieval_terms_without_stopwords(subject, english_stopwords))

    seed_terms: list[str] = []
    result: list[str] = []
    for term in candidates:
        clean = normalize_focus_term(term)
        if clean and clean not in result:
            result.append(clean)
            seed_terms.append(clean)
    for term in _project_map_focus_candidates(project_map, seed_terms):
        clean = normalize_focus_term(term)
        if clean and clean not in result:
            result.append(clean)
    return result[:32]


def cjk_entity_candidates(text: str) -> list[str]:
    result: list[str] = []
    for block in re.findall(r"[\u4e00-\u9fff]{2,}", str(text or "")):
        if len(block) <= 6:
            result.append(block)
    return dedupe_queries(result, limit=8)


def metadata_focus_stats(conn: sqlite3.Connection, term: str, *, limit: int) -> dict[str, Any]:
    pattern = f"%{term}%"
    sources: list[str] = []
    seen: set[str] = set()
    counts = {
        "file_count": int(
            conn.execute(
                """
                SELECT COUNT(DISTINCT source_path)
                FROM files
                WHERE source_path LIKE ? OR normalized_path LIKE ? OR summary LIKE ?
                """,
                (pattern, pattern, pattern),
            ).fetchone()[0]
        ),
        "tag_count": int(
            conn.execute(
                """
                SELECT COUNT(DISTINCT source_path)
                FROM tags
                WHERE tag LIKE ?
                """,
                (pattern,),
            ).fetchone()[0]
        ),
        "symbol_count": int(
            conn.execute(
                """
                SELECT COUNT(DISTINCT source_path)
                FROM symbols
                WHERE symbol LIKE ?
                """,
                (pattern,),
            ).fetchone()[0]
        ),
    }
    counts["source_count"] = int(
        conn.execute(
            """
            SELECT COUNT(DISTINCT source_path)
            FROM (
                SELECT source_path
                FROM files
                WHERE source_path LIKE ? OR normalized_path LIKE ? OR summary LIKE ?
                UNION
                SELECT source_path
                FROM tags
                WHERE tag LIKE ?
                UNION
                SELECT source_path
                FROM symbols
                WHERE symbol LIKE ?
            )
            """,
            (pattern, pattern, pattern, pattern, pattern),
        ).fetchone()[0]
    )
    sample_queries = {
        "files": (
            """
            SELECT source_path
            FROM files
            WHERE source_path LIKE ? OR normalized_path LIKE ? OR summary LIKE ?
            LIMIT ?
            """,
            (pattern, pattern, pattern, limit),
        ),
        "tags": (
            """
            SELECT DISTINCT source_path
            FROM tags
            WHERE tag LIKE ?
            LIMIT ?
            """,
            (pattern, limit),
        ),
        "symbols": (
            """
            SELECT DISTINCT source_path
            FROM symbols
            WHERE symbol LIKE ?
            LIMIT ?
            """,
            (pattern, limit),
        ),
    }
    for sql, params in sample_queries.values():
        rows = conn.execute(sql, params).fetchall()
        for row in rows:
            source_path = str(row["source_path"])
            if source_path not in seen:
                seen.add(source_path)
                sources.append(source_path)
    return {**counts, "sources": sources[:limit]}


def term_specificity_score(term: str) -> float:
    text = str(term or "").strip()
    if not text:
        return 0.0
    if re.fullmatch(r"[\u4e00-\u9fff]+", text):
        return min(48.0, len(text) * 5.5)
    if re.search(r"[./:_-]", text):
        return min(44.0, 14.0 + len(text) * 1.5)
    if re.search(r"\d", text):
        return min(40.0, 12.0 + len(text) * 1.2)
    return min(34.0, 6.0 + len(text) * 1.1)


def normalize_focus_term(term: str) -> str:
    text = str(term or "").strip()
    if not text:
        return ""
    if looks_like_path_query(text):
        text = path_query_label(text)
    if re.fullmatch(r"[\u4e00-\u9fff]{2,16}", text):
        return text
    terms = retrieval_query_terms(text)
    if not terms:
        return ""
    if len(terms) == 1:
        return terms[0]
    return " ".join(terms[:4]).strip()[:MAX_RETRIEVAL_QUERY_CHARS]


def fallback_focus_terms(
    question: str,
    *,
    english_stopwords: set[str] | frozenset[str] | None = None,
) -> list[str]:
    terms: list[str] = []
    terms.extend(cjk_phrase_queries(question))
    terms.extend(_retrieval_terms_without_stopwords(question, english_stopwords))
    terms.extend(exact_token_queries(question, english_stopwords=english_stopwords))
    return dedupe_queries([term for term in terms if normalize_focus_term(term)], limit=8)


def focus_terms(
    question: str,
    analysis: dict[str, Any],
    *,
    english_stopwords: set[str] | frozenset[str] | None = None,
) -> list[str]:
    dynamic_terms = string_list(analysis.get("dynamic_focus_terms"))
    if dynamic_terms:
        return dedupe_queries(dynamic_terms, limit=8)
    return fallback_focus_terms(question, english_stopwords=english_stopwords)


def term_in_hit(term: str, hit: Any) -> bool:
    text = str(term).strip().casefold()
    if not text:
        return False
    tags = string_list(getattr(hit, "tags", []))
    haystack = " ".join(
        [
            str(getattr(hit, "source_path", "") or ""),
            str(getattr(hit, "normalized_path", "") or ""),
            str(getattr(hit, "summary", "") or ""),
            str(getattr(hit, "text", "") or ""),
            " ".join(tags),
        ]
    ).casefold()
    if text in haystack:
        return True
    if re.fullmatch(r"[\u4e00-\u9fff]{2,}", text):
        return cjk_overlap_ratio(text, haystack) >= 0.72
    return False


def exact_token_queries(
    question: str,
    *,
    english_stopwords: set[str] | frozenset[str] | None = None,
) -> list[str]:
    stopwords = english_stopwords or frozenset()
    tokens = [
        token
        for token in re.findall(r"[A-Za-z0-9_./:-]{2,}", question)
        if token.casefold() not in stopwords
        if any(char.isalpha() for char in token) or any(char.isdigit() for char in token)
    ]
    return dedupe_queries(tokens, limit=4)


def cjk_phrase_queries(question: str) -> list[str]:
    phrases: list[str] = []
    splitter = r"(?:我想知道|想知道|我想了解|了解|帮我|请|关于|有关|一下|这个|这些|那个|那些|的|吗|呢|是)"
    for block in re.findall(r"[\u4e00-\u9fff]{4,}", question):
        if not is_low_signal_cjk_query_term(block) and len(block) <= 16:
            phrases.append(block)
        for part in re.split(splitter, block):
            clean = part.strip()
            if len(clean) >= 4 and not is_low_signal_cjk_query_term(clean):
                phrases.append(clean)
    return dedupe_queries(phrases, limit=5)


def _project_map_focus_candidates(project_map: dict[str, Any], seed_terms: list[str]) -> list[str]:
    if not seed_terms:
        return []
    result: list[str] = []
    for key in ("relevant_symbols", "relevant_paths"):
        items = project_map.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if key == "relevant_symbols" and item.get("matched") is False:
                continue
            haystack = " ".join(
                [
                    str(item.get("source_path") or ""),
                    str(item.get("normalized_path") or ""),
                    str(item.get("summary") or ""),
                    str(item.get("symbol") or ""),
                    str(item.get("kind") or ""),
                    " ".join(string_list(item.get("tags"))),
                ]
            )
            if not any(term_in_text(term, haystack) for term in seed_terms):
                continue
            symbol = str(item.get("symbol") or "")
            result.extend(string_list(item.get("tags")))
            if symbol:
                result.append(symbol)
    return dedupe_queries(result, limit=12)


def _retrieval_terms_without_stopwords(
    text: str,
    english_stopwords: set[str] | frozenset[str] | None,
) -> list[str]:
    stopwords = english_stopwords or frozenset()
    return [term for term in retrieval_query_terms(text) if term.casefold() not in stopwords]


__all__ = [
    "cjk_entity_candidates",
    "cjk_phrase_queries",
    "dynamic_focus_candidates",
    "dynamic_focus_terms",
    "exact_token_queries",
    "fallback_focus_terms",
    "focus_terms",
    "metadata_focus_stats",
    "normalize_focus_term",
    "term_in_hit",
    "term_specificity_score",
]
