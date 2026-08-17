"""Dependency-free mixed Chinese/Latin near-duplicate detection."""

from __future__ import annotations

import re

from search_agent.ports.segmentation import SegmentationPort

_SPACE = re.compile(r"\s+")
_word_or_cjk = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_english_stopwords = frozenset({"a", "an", "the"})


def normalize_text(text: str, segmenter: SegmentationPort | None = None) -> str:
    if segmenter is not None:
        return _SPACE.sub(" ", " ".join(segmenter.segment_terms(text))).strip()
    tokens = _word_or_cjk.findall(text.casefold())
    return _SPACE.sub(" ", " ".join(tokens)).strip()


def text_features(text: str, segmenter: SegmentationPort | None = None) -> frozenset[str]:
    if segmenter is not None:
        return segmenter.segment_features(text)
    features: set[str] = set()
    for token in _word_or_cjk.findall(text.casefold()):
        if any("\u4e00" <= character <= "\u9fff" for character in token):
            if len(token) == 1:
                features.add(token)
            else:
                features.update(token[index : index + 2] for index in range(len(token) - 1))
        else:
            if token not in _english_stopwords:
                features.add(token)
    return frozenset(features)


def jaccard_similarity(left: str, right: str, segmenter: SegmentationPort | None = None) -> float:
    left_features = text_features(left, segmenter)
    right_features = text_features(right, segmenter)
    if not left_features and not right_features:
        return 1.0
    union = left_features | right_features
    if not union:
        return 0.0
    return len(left_features & right_features) / len(union)


def matched_query_terms(
    query: str, evidence: str, segmenter: SegmentationPort | None = None
) -> tuple[str, ...]:
    query_features = text_features(query, segmenter)
    evidence_features = text_features(evidence, segmenter)
    return tuple(sorted(query_features & evidence_features))
