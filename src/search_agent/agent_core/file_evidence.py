from __future__ import annotations

import re
from typing import Any


DEFAULT_DIRECT_CHAR_LIMIT = 80_000
DEFAULT_FOCUSED_CHAR_BUDGET = 120_000
DEFAULT_SEGMENT_CHARS = 8_000


def select_file_evidence_text(
    text: str,
    focus_terms: list[str],
    *,
    summary_like: bool = False,
    direct_char_limit: int = DEFAULT_DIRECT_CHAR_LIMIT,
    focused_char_budget: int = DEFAULT_FOCUSED_CHAR_BUDGET,
    segment_chars: int = DEFAULT_SEGMENT_CHARS,
) -> tuple[str, dict[str, Any]]:
    """Select answer evidence from a potentially large normalized/source file."""

    original_chars = len(text)
    if original_chars <= direct_char_limit:
        return text, {
            "strategy": "full_mirror",
            "truncated": False,
            "original_chars": original_chars,
            "evidence_chars": original_chars,
            "selected_segments": [],
        }

    windows = file_evidence_windows(text, segment_chars=segment_chars)
    if not windows:
        return text[:direct_char_limit], {
            "strategy": "head_fallback",
            "truncated": True,
            "original_chars": original_chars,
            "evidence_chars": min(original_chars, direct_char_limit),
            "selected_segments": [{"start_line": 1, "end_line": 1, "score": 0.0}],
        }

    terms = _dedupe_terms(focus_terms, limit=18)
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for index, window in enumerate(windows):
        segment = str(window["text"])
        focus_hits = sum(1 for term in terms if _term_in_text(term, segment))
        score = _fuzzy_relevance(terms, segment) + focus_hits * 18
        if index == 0:
            score += 8 if summary_like else 2
        if index == len(windows) - 1:
            score += 3
        scored.append((score, index, window))

    selected_indexes: set[int] = set()
    if summary_like:
        selected_indexes.add(0)
        selected_indexes.add(len(windows) - 1)
        step = max(1, len(windows) // 5)
        selected_indexes.update(range(0, len(windows), step))

    for score, index, _window in sorted(scored, key=lambda item: item[0], reverse=True):
        if score <= 0 and selected_indexes:
            continue
        selected_indexes.add(index)
        if len(selected_indexes) >= 16:
            break
    if not selected_indexes:
        selected_indexes.add(0)

    parts: list[str] = []
    selected_segments: list[dict[str, Any]] = []
    used = 0
    score_by_index = {index: score for score, index, _window in scored}
    for index in sorted(selected_indexes):
        window = windows[index]
        segment = str(window["text"]).strip()
        if not segment:
            continue
        header = (
            f"\n\n<!-- mirror segment {len(selected_segments) + 1}; "
            f"lines {window['start_line']}-{window['end_line']}; "
            f"chars {window['start_char']}-{window['end_char']}; "
            f"score {score_by_index.get(index, 0):.1f} -->\n"
        )
        remaining = focused_char_budget - used - len(header)
        if remaining <= 0:
            break
        if len(segment) > remaining:
            segment = segment[:remaining].rstrip()
        parts.append(header + segment)
        used += len(header) + len(segment)
        selected_segments.append(
            {
                "start_line": int(window["start_line"]),
                "end_line": int(window["end_line"]),
                "start_char": int(window["start_char"]),
                "end_char": int(window["end_char"]),
                "score": round(float(score_by_index.get(index, 0.0)), 1),
            }
        )
        if used >= focused_char_budget:
            break

    evidence = (
        f"<!-- full mirror was {original_chars} chars; "
        f"focused excerpt selected {len(selected_segments)} segments; "
        f"not a head-only truncation -->"
        + "".join(parts)
    ).strip()
    return evidence, {
        "strategy": "focused_excerpt",
        "truncated": True,
        "original_chars": original_chars,
        "evidence_chars": len(evidence),
        "selected_segments": selected_segments,
        "segment_count": len(windows),
    }


def file_evidence_windows(text: str, *, segment_chars: int = DEFAULT_SEGMENT_CHARS) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    buffer: list[str] = []
    start_line = 1
    start_char = 0
    current_chars = 0
    char_cursor = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        line_with_break = line + "\n"
        if buffer and current_chars + len(line_with_break) > segment_chars:
            segment = "".join(buffer).rstrip()
            end_char = char_cursor
            windows.append(
                {
                    "start_line": start_line,
                    "end_line": line_number - 1,
                    "start_char": start_char,
                    "end_char": end_char,
                    "text": segment,
                }
            )
            buffer = []
            start_line = line_number
            start_char = char_cursor
            current_chars = 0
        if len(line_with_break) > segment_chars:
            for offset in range(0, len(line_with_break), segment_chars):
                part = line_with_break[offset : offset + segment_chars]
                windows.append(
                    {
                        "start_line": line_number,
                        "end_line": line_number,
                        "start_char": char_cursor + offset,
                        "end_char": char_cursor + offset + len(part),
                        "text": part.rstrip(),
                    }
                )
            char_cursor += len(line_with_break)
            start_line = line_number + 1
            start_char = char_cursor
            buffer = []
            current_chars = 0
            continue
        buffer.append(line_with_break)
        current_chars += len(line_with_break)
        char_cursor += len(line_with_break)
    if buffer:
        windows.append(
            {
                "start_line": start_line,
                "end_line": start_line + len(buffer) - 1,
                "start_char": start_char,
                "end_char": char_cursor,
                "text": "".join(buffer).rstrip(),
            }
        )
    return windows


def best_markdown_page_span(text: str, focus_terms: list[str]) -> str:
    headings = list(re.finditer(r"(?m)^##\s+Page\s+(\d+)\s*$", text))
    if not headings:
        return ""
    terms = _dedupe_terms(focus_terms, limit=18)
    best_span = ""
    best_score = 0.0
    for index, heading in enumerate(headings):
        start = heading.start()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        section = text[start:end]
        score = _fuzzy_relevance(terms, section)
        if score > best_score:
            best_score = score
            best_span = f"P{heading.group(1)}"
    return best_span if best_score > 0 else ""


def _dedupe_terms(values: list[str], *, limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).split()).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]


def _term_in_text(term: str, text: str) -> bool:
    folded = text.casefold()
    value = str(term or "").strip().casefold()
    if not value:
        return False
    if value in folded:
        return True
    if re.fullmatch(r"[\u4e00-\u9fff]{2,}", value):
        return _cjk_overlap_ratio(value, folded) >= 0.72
    return False


def _cjk_overlap_ratio(term: str, haystack: str) -> float:
    chars = {char for char in str(term or "") if "\u4e00" <= char <= "\u9fff"}
    if len(chars) < 4:
        return 0.0
    return sum(1 for char in chars if char in haystack) / max(len(chars), 1)


def _fuzzy_relevance(terms: list[str], haystack: str) -> float:
    folded = haystack.casefold()
    score = 0.0
    for term in terms:
        text = str(term).strip().casefold()
        if not text:
            continue
        if text in folded:
            score += 8 + min(len(text), 8)
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]{2,}", text):
            ratio = _cjk_overlap_ratio(text, folded)
            if ratio <= 0:
                continue
            if ratio >= 0.72:
                score += 4 + min(len(text), 10) * ratio
    return score


__all__ = ["best_markdown_page_span", "file_evidence_windows", "select_file_evidence_text"]
