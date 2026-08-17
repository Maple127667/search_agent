"""Jieba-based Chinese/English text segmentation adapter."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset({"a", "an", "the"})
_jieba_initialized = False


def _ensure_jieba() -> None:
    """Lazily initialize jieba on first use. Idempotent and thread-safe (GIL protects)."""
    global _jieba_initialized
    if _jieba_initialized:
        return
    import jieba  # type: ignore[import-untyped]

    jieba.initialize()
    jieba.setLogLevel(logging.WARNING)
    _jieba_initialized = True


class JiebaSegmenter:
    """SegmentationPort implementation using jieba.lcut_for_search with HMM=False.

    HMM=False is CRITICAL: HMM new-word discovery is non-deterministic across runs,
    which would break BM25 scoring consistency between index time and query time.

    Whitespace-only tokens produced by jieba for Latin text with spaces are filtered
    out — they carry no semantic meaning and would break the FTS/terms consistency
    contract required for correct BM25 scoring.
    """

    def segment_for_fts(self, text: str) -> str:
        # Delegates to segment_terms so that .split() of the result is provably
        # equal to list(segment_terms(text)). This is the BM25 consistency contract.
        return " ".join(self.segment_terms(text))

    def segment_terms(self, text: str) -> tuple[str, ...]:
        if not text:
            return ()
        _ensure_jieba()
        import jieba

        terms = (t for t in jieba.lcut_for_search(text.lower(), HMM=False) if t.strip())
        return tuple(dict.fromkeys(terms))  # dedup preserving order

    def segment_weighted(self, text: str) -> tuple[tuple[str, float], ...]:
        if not text:
            return ()
        _ensure_jieba()
        import jieba

        terms = (t for t in jieba.lcut_for_search(text.lower(), HMM=False) if t.strip())
        best: dict[str, float] = {}
        for term in terms:
            weight = 3.0 if term.isascii() else 1.0
            best[term] = max(best.get(term, 0.0), weight)
        return tuple((t, w) for t, w in best.items())

    def segment_features(self, text: str) -> frozenset[str]:
        if not text:
            return frozenset()
        _ensure_jieba()
        import jieba

        terms = (t for t in jieba.lcut_for_search(text.lower(), HMM=False) if t.strip())
        return frozenset(t for t in terms if t not in _STOPWORDS)
