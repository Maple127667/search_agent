from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import re
import sqlite3

from .indexer import INDEX_FILENAME, build_index
from .llm import ChatClient


EVIDENCE_PRIORITY = {
    "runtime_code": 70,
    "memory": 65,
    "test": 60,
    "config": 55,
    "doc": 40,
    "media": 30,
    "data": 25,
    "generic": 10,
    "": 0,
}

STRUCTURED_SPAN_PRIORITY = {
    "metadata": 18,
    "comments": 18,
    "tracked_changes": 18,
    "content_controls": 18,
    "workbook_structure": 16,
    "tables": 16,
    "alt_text": 14,
    "form_fields": 14,
    "annotations": 14,
    "outline": 12,
}


@dataclass(frozen=True, slots=True)
class Citation:
    source_path: str
    normalized_path: str
    span: str
    evidence_type: str
    summary: str = ""


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: str
    source_path: str
    normalized_path: str
    span: str
    text: str
    summary: str
    tags: list[str]
    evidence_type: str
    score: float
    reason: str
    collector: str = ""
    collector_score: float = 0.0
    collector_notes: str = ""

    def citation(self) -> Citation:
        return Citation(
            source_path=self.source_path,
            normalized_path=self.normalized_path,
            span=self.span,
            evidence_type=self.evidence_type,
            summary=self.summary,
        )


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    hits: list[SearchHit]
    tool_calls: list[dict]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [asdict(item) for item in self.citations],
            "hits": [asdict(item) for item in self.hits],
            "tool_calls": self.tool_calls,
        }


def retrieve(normalized_root: str | Path, query: str, *, limit: int = 8) -> list[SearchHit]:
    root = Path(normalized_root).resolve()
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        build_index(root)
    terms = _query_terms(query)
    hits: dict[str, SearchHit] = {}
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        _fts_search(conn, query, terms, hits, limit=max(limit * 4, 20))
        _metadata_search(conn, terms, hits, limit=max(limit * 4, 20))
    finally:
        conn.close()
    ranked = sorted(hits.values(), key=lambda item: item.score, reverse=True)
    return ranked[:limit]


def ask(
    normalized_root: str | Path,
    question: str,
    *,
    client: ChatClient | None = None,
    limit: int = 8,
) -> Answer:
    hits = retrieve(normalized_root, question, limit=limit)
    tool_calls = [{"name": "retrieve", "args": {"query": question, "limit": limit}, "result_count": len(hits)}]
    citations = _dedupe_citations([hit.citation() for hit in hits])
    if not hits:
        return Answer(
            question=question,
            answer="没有检索到足够证据。请先确认镜像库已经同步并建立索引。",
            citations=[],
            hits=[],
            tool_calls=tool_calls,
        )
    if client is None:
        answer_text = _fallback_answer(question, hits)
    else:
        answer_text = _llm_answer(client, question, hits)
    return Answer(question=question, answer=answer_text, citations=citations, hits=hits, tool_calls=tool_calls)


def _fts_search(
    conn: sqlite3.Connection,
    query: str,
    terms: list[str],
    hits: dict[str, SearchHit],
    *,
    limit: int,
) -> None:
    match_query = _fts_query(terms)
    if not match_query:
        return
    try:
        rows = conn.execute(
            """
            SELECT c.*, rank
            FROM fts_chunks
            JOIN chunks c ON c.chunk_id = fts_chunks.chunk_id
            WHERE fts_chunks MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (match_query, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    for row in rows:
        hit = _row_to_hit(row, reason="fts", bonus=40 + _term_bonus(query, row["text"]))
        _merge_hit(hits, hit)


def _metadata_search(
    conn: sqlite3.Connection,
    terms: list[str],
    hits: dict[str, SearchHit],
    *,
    limit: int,
) -> None:
    if not terms:
        return
    source_paths: list[str] = []
    seen_sources: set[str] = set()
    for term in _metadata_terms(terms):
        pattern = f"%{term}%"
        rows = conn.execute(
            """
            SELECT *
            FROM chunks
            WHERE source_path LIKE ?
               OR normalized_path LIKE ?
               OR summary LIKE ?
               OR tags LIKE ?
               OR text LIKE ?
            LIMIT ?
            """,
            (pattern, pattern, pattern, pattern, pattern, limit),
        ).fetchall()
        for row in rows:
            hit = _row_to_hit(row, reason="metadata", bonus=25 + _term_bonus(" ".join(terms), row["text"]))
            _merge_hit(hits, hit)
        for table, column in (("tags", "tag"), ("symbols", "symbol")):
            rows = conn.execute(
                f"""
                SELECT DISTINCT source_path
                FROM {table}
                WHERE {column} LIKE ?
                LIMIT ?
                """,
                (pattern, limit),
            ).fetchall()
            for row in rows:
                source_path = str(row["source_path"])
                if source_path not in seen_sources:
                    seen_sources.add(source_path)
                    source_paths.append(source_path)
                if len(source_paths) >= limit:
                    break
            if len(source_paths) >= limit:
                break
        if len(source_paths) >= limit:
            break
    for source_path in source_paths[:limit]:
        rows = conn.execute(
            """
            SELECT *
            FROM chunks
            WHERE source_path = ?
            LIMIT 3
            """,
            (source_path,),
        ).fetchall()
        for row in rows:
            hit = _row_to_hit(row, reason="metadata", bonus=25 + _term_bonus(" ".join(terms), row["text"]))
            _merge_hit(hits, hit)


def _metadata_terms(terms: list[str]) -> list[str]:
    result: list[str] = []
    for term in terms:
        if len(term) > 80:
            continue
        is_cjk = bool(re.fullmatch(r"[\u4e00-\u9fff]{2,}", term))
        if len(term) < 3 and not re.search(r"\d", term) and not is_cjk:
            continue
        if term not in result:
            result.append(term)
        if len(result) >= 6:
            break
    return result


def _row_to_hit(row: sqlite3.Row, *, reason: str, bonus: float) -> SearchHit:
    evidence = str(row["evidence_type"] or "")
    span = str(row["span"] or "")
    score = bonus + EVIDENCE_PRIORITY.get(evidence, 0) + STRUCTURED_SPAN_PRIORITY.get(span, 0)
    return SearchHit(
        chunk_id=str(row["chunk_id"]),
        source_path=str(row["source_path"]),
        normalized_path=str(row["normalized_path"]),
        span=span,
        text=str(row["text"] or ""),
        summary=str(row["summary"] or ""),
        tags=[item for item in str(row["tags"] or "").split() if item],
        evidence_type=evidence,
        score=score,
        reason=reason,
    )


def _merge_hit(hits: dict[str, SearchHit], hit: SearchHit) -> None:
    current = hits.get(hit.chunk_id)
    if current is None or hit.score > current.score:
        hits[hit.chunk_id] = hit


def _llm_answer(client: ChatClient, question: str, hits: list[SearchHit]) -> str:
    context = [
        {
            "source_path": hit.source_path,
            "normalized_path": hit.normalized_path,
            "span": hit.span,
            "evidence_type": hit.evidence_type,
            "summary": hit.summary,
            "text": hit.text[:2200],
        }
        for hit in hits
    ]
    response = client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You answer in Chinese from provided evidence only. Cite source_path and span. "
                    "If evidence is insufficient or conflicting, say so. Do not present inferences as facts."
                ),
            },
            {"role": "user", "content": json.dumps({"question": question, "evidence": context}, ensure_ascii=False)},
        ],
        max_tokens=1800,
        temperature=0.1,
    )
    return response.strip()


def _fallback_answer(question: str, hits: list[SearchHit]) -> str:
    lines = [f"基于当前索引，和问题“{question}”最相关的证据是：", ""]
    for index, hit in enumerate(hits[:5], start=1):
        snippet = " ".join(hit.text.split())[:320]
        lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    lines.append("")
    lines.append("未配置问答 LLM，因此这里只给出证据摘要；使用 --env-file 配置模型后可生成完整回答。")
    return "\n".join(lines)


def _query_terms(query: str) -> list[str]:
    terms = re.findall(r"[A-Za-z0-9_./:-]{2,}|[\u4e00-\u9fff]{2,}", query.casefold())
    stop = {"what", "where", "which", "how", "the", "and", "是否", "什么", "哪里", "如何"}
    stop.update({"is", "are", "define", "defined", "definition", "file", "give", "line"})
    result: list[str] = []
    for term in terms:
        if len(term) > 80:
            continue
        if term not in stop and term not in result:
            result.append(term)
        if len(result) >= 16:
            break
    return result


def _fts_query(terms: list[str]) -> str:
    escaped = []
    for term in terms[:12]:
        if re.fullmatch(r"[A-Za-z0-9_./:-]+", term):
            escaped.append(f'"{term}"')
        else:
            escaped.append(term)
    return " OR ".join(escaped)


def _term_bonus(query: str, text: str) -> float:
    folded = text.casefold()
    terms = _query_terms(query)
    matched = [term for term in terms if term in folded]
    bonus = len(matched) * 6
    normalized_query = " ".join(str(query).casefold().split())
    normalized_text = " ".join(folded.split())
    if len(normalized_query) >= 4 and normalized_query in normalized_text:
        bonus += 60
    if terms and len(matched) == len(terms):
        bonus += 40
    return bonus


def _dedupe_citations(citations: list[Citation]) -> list[Citation]:
    result: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for citation in citations:
        key = (citation.source_path, citation.span)
        if key not in seen:
            seen.add(key)
            result.append(citation)
    return result
