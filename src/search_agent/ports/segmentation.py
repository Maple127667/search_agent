"""Segmentation port for Chinese/English text tokenization."""

from __future__ import annotations

from typing import Protocol


class SegmentationPort(Protocol):
    """Contract for text segmentation across lexical/structural/memory/similarity indices."""

    def segment_for_fts(self, text: str) -> str:
        """Segment text into space-separated terms for FTS5 unicode61 indexing/querying.

        Used at both write time (storing pre-segmented text in FTS5) and query time
        (building MATCH expressions). The output, when split by whitespace, must equal
        the output of segment_terms() for the same input — this consistency is required
        for correct BM25 scoring.
        """
        ...

    def segment_terms(self, text: str) -> tuple[str, ...]:
        """Segment text into a deduplicated tuple of term strings.

        Used for building FTS5 MATCH expressions and LIKE patterns.
        Terms are casefolded. Order is preserved (first occurrence wins).
        """
        ...

    def segment_weighted(self, text: str) -> tuple[tuple[str, float], ...]:
        """Segment text into (term, weight) pairs for structural substring scoring.

        ASCII-only terms get weight 3.0 (naturally meaningful keywords like 'latex', 'aaai').
        CJK-containing terms get weight 1.0. Deduplication keeps the maximum weight per term.
        """
        ...

    def segment_features(self, text: str) -> frozenset[str]:
        """Segment text into a frozenset of features for Jaccard similarity.

        Terms are casefolded. English stopwords {'a', 'an', 'the'} are removed.
        """
        ...
