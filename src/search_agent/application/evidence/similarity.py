"""Dependency-free mixed Chinese/Latin near-duplicate detection."""

from __future__ import annotations

import re

_WORD_OR_CJK = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_SPACE = re.compile(r"\s+")
_ENGLISH_STOPWORDS = frozenset({"a", "an", "the"})


def normalize_text(text: str) -> str:
    tokens = _WORD_OR_CJK.findall(text.casefold())
    return _SPACE.sub(" ", " ".join(tokens)).strip()


def text_features(text: str) -> frozenset[str]:
    features: set[str] = set()
    for token in _WORD_OR_CJK.findall(text.casefold()):
        if any("\u4e00" <= character <= "\u9fff" for character in token):
            if len(token) == 1:
                features.add(token)
            else:
                features.update(token[index : index + 2] for index in range(len(token) - 1))
        else:
            if token not in _ENGLISH_STOPWORDS:
                features.add(token)
    return frozenset(features)


def jaccard_similarity(left: str, right: str) -> float:
    left_features = text_features(left)
    right_features = text_features(right)
    if not left_features and not right_features:
        return 1.0
    union = left_features | right_features
    if not union:
        return 0.0
    return len(left_features & right_features) / len(union)


def matched_query_terms(query: str, evidence: str) -> tuple[str, ...]:
    query_features = text_features(query)
    evidence_features = text_features(evidence)
    return tuple(sorted(query_features & evidence_features))
