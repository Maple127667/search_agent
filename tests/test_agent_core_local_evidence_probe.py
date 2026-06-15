from pathlib import Path

from search_agent.agent_core.local_evidence_probe import local_evidence_route_probe
from search_agent.retrieval import SearchHit


def _hit(
    text: str,
    *,
    source_path: str = "controller.cpp",
    evidence_type: str = "runtime_code",
    score: float = 100.0,
) -> SearchHit:
    return SearchHit(
        chunk_id=source_path,
        source_path=source_path,
        normalized_path=f"{source_path}.md",
        span="L1-L4",
        text=text,
        summary=text[:80],
        tags=["control"],
        evidence_type=evidence_type,
        score=score,
        reason="test",
    )


def _dedupe(values: list[str], limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            result.append(value)
    return result[:limit]


def _term_in_text(term: str, text: str) -> bool:
    return term.casefold() in text.casefold()


def _fuzzy(terms: list[str], text: str) -> float:
    return sum(16 for term in terms if term.casefold() in text.casefold())


def _probe(
    root: Path,
    message: str,
    *,
    focus_terms: list[str] | None = None,
    fallback_terms: list[str] | None = None,
    hits: list[SearchHit] | None = None,
    fail: bool = False,
) -> dict[str, object]:
    def retrieve_fn(_root: Path, _query: str, _limit: int) -> list[SearchHit]:
        if fail:
            raise RuntimeError("retrieve boom")
        return hits or []

    return local_evidence_route_probe(
        root,
        message,
        index_filename="index.sqlite",
        focus_terms=focus_terms or [],
        fallback_terms=fallback_terms or [],
        retrieve_fn=retrieve_fn,
        term_in_text=_term_in_text,
        fuzzy_relevance=_fuzzy,
        dedupe_terms=_dedupe,
    )


def test_local_evidence_probe_reports_missing_index(tmp_path: Path) -> None:
    assert _probe(tmp_path, "apply_action", focus_terms=["apply_action"]) == {
        "should_answer": False,
        "reason": "index_missing",
    }


def test_local_evidence_probe_requires_terms_or_symbols(tmp_path: Path) -> None:
    (tmp_path / "index.sqlite").write_text("", encoding="utf-8")

    result = _probe(tmp_path, "你好")

    assert result == {"should_answer": False, "reason": "message_has_too_little_retrieval_signal"}


def test_local_evidence_probe_handles_retrieve_errors_and_empty_hits(tmp_path: Path) -> None:
    (tmp_path / "index.sqlite").write_text("", encoding="utf-8")

    failed = _probe(tmp_path, "apply_action", focus_terms=["apply_action"], fail=True)
    empty = _probe(tmp_path, "apply_action", focus_terms=["apply_action"], hits=[])

    assert failed["reason"] == "retrieve_failed"
    assert failed["error"] == "retrieve boom"
    assert empty == {"should_answer": False, "reason": "no_local_hits"}


def test_local_evidence_probe_promotes_strong_local_match(tmp_path: Path) -> None:
    (tmp_path / "index.sqlite").write_text("", encoding="utf-8")
    hit = _hit("void apply_action() { RouteProbeNeedle writes target joint position commands; }")

    result = _probe(tmp_path, "apply_action 输出到哪里？", focus_terms=["apply_action"], hits=[hit])

    assert result["should_answer"] is True
    assert result["reason"] == "local_evidence_probe_strong_match"
    assert result["top"][0]["source_path"] == "controller.cpp"  # type: ignore[index]
    assert "apply_action" in result["top"][0]["matched_terms"]  # type: ignore[index]


def test_local_evidence_probe_keeps_weak_or_noisy_hits_as_conversation(tmp_path: Path) -> None:
    (tmp_path / "index.sqlite").write_text("", encoding="utf-8")
    hit = _hit("unrelated documentation", evidence_type="doc", score=10)

    result = _probe(tmp_path, "apply_action 输出到哪里？", focus_terms=["apply_action"], hits=[hit])

    assert result["should_answer"] is False
    assert result["reason"] == "local_evidence_probe_weak_or_noisy"
