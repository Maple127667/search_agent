"""Tests for the JiebaSegmenter SegmentationPort implementation.

Golden outputs were captured by running JiebaSegmenter (jieba 0.42.1, HMM=False)
and are locked here to detect any drift in segmentation behaviour that would
break BM25 scoring consistency between index time and query time.
"""

from __future__ import annotations

import pytest

from search_agent.adapters.segmentation import JiebaSegmenter

# ---------------------------------------------------------------------------
# Golden inputs shared across multiple tests.
# ---------------------------------------------------------------------------

_GOLDEN_INPUTS = [
    "latex格式有什么要求",
    "恢复演练多久执行一次",
    "AAAI投稿截止日期",
    "the backup policy",
    "我需要知道latex格式",
    "",
    "!!!",
    "restore backup procedure",
]


@pytest.fixture
def segmenter() -> JiebaSegmenter:
    return JiebaSegmenter()


# ---------------------------------------------------------------------------
# segment_for_fts
# ---------------------------------------------------------------------------

def test_segment_for_fts_cjk_mixed(segmenter: JiebaSegmenter) -> None:
    result = segmenter.segment_for_fts("latex格式有什么要求")
    terms = result.split()
    assert "latex" in terms
    assert "格式" in terms
    assert result == "latex 格式 有 什么 要求"


def test_segment_for_fts_pure_cjk(segmenter: JiebaSegmenter) -> None:
    result = segmenter.segment_for_fts("恢复演练多久执行一次")
    assert result == "恢复 演练 多久 执行 一次"


def test_segment_for_fts_ascii_entity(segmenter: JiebaSegmenter) -> None:
    # AAAI is casefolded to 'aaai' — FTS5 unicode61 lowercases anyway.
    result = segmenter.segment_for_fts("AAAI投稿截止日期")
    terms = result.split()
    assert "aaai" in terms
    assert "投稿" in terms
    assert result == "aaai 投稿 截止 日期"


def test_segment_for_fts_english(segmenter: JiebaSegmenter) -> None:
    result = segmenter.segment_for_fts("the backup policy")
    terms = result.split()
    assert "backup" in terms
    assert "policy" in terms
    assert "the" in terms


def test_segment_for_fts_empty(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_for_fts("") == ""


def test_segment_for_fts_idempotent(segmenter: JiebaSegmenter) -> None:
    text = "latex格式有什么要求"
    first = segmenter.segment_for_fts(text)
    second = segmenter.segment_for_fts(text)
    assert first == second


# ---------------------------------------------------------------------------
# segment_terms
# ---------------------------------------------------------------------------

def test_segment_terms_cjk_mixed(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_terms("latex格式有什么要求") == (
        "latex",
        "格式",
        "有",
        "什么",
        "要求",
    )


def test_segment_terms_dedup(segmenter: JiebaSegmenter) -> None:
    # Repeated terms collapse to a single entry; order of first occurrence preserved.
    assert segmenter.segment_terms("the the the") == ("the",)
    assert segmenter.segment_terms("latex latex") == ("latex",)


def test_segment_terms_casefolded(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_terms("Latex LATEX") == ("latex",)
    assert segmenter.segment_terms("AAAI") == ("aaai",)


def test_segment_terms_empty(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_terms("") == ()


def test_segment_terms_order_preserved(segmenter: JiebaSegmenter) -> None:
    terms = segmenter.segment_terms("我需要知道latex格式")
    assert terms == ("我", "需要", "知道", "latex", "格式")


# ---------------------------------------------------------------------------
# segment_weighted
# ---------------------------------------------------------------------------

def test_segment_weighted_ascii_high_weight(segmenter: JiebaSegmenter) -> None:
    weighted = dict(segmenter.segment_weighted("latex格式有什么要求"))
    assert weighted["latex"] == 3.0


def test_segment_weighted_cjk_weight(segmenter: JiebaSegmenter) -> None:
    weighted = dict(segmenter.segment_weighted("latex格式有什么要求"))
    assert weighted["格式"] == 1.0
    assert weighted["有"] == 1.0
    assert weighted["什么"] == 1.0
    assert weighted["要求"] == 1.0


def test_segment_weighted_full_output(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_weighted("latex格式有什么要求") == (
        ("latex", 3.0),
        ("格式", 1.0),
        ("有", 1.0),
        ("什么", 1.0),
        ("要求", 1.0),
    )


def test_segment_weighted_dedup_max(segmenter: JiebaSegmenter) -> None:
    # Duplicate terms produce a single entry with the maximum weight.
    assert segmenter.segment_weighted("latex latex") == (("latex", 3.0),)
    assert segmenter.segment_weighted("the the the") == (("the", 3.0),)


def test_segment_weighted_empty(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_weighted("") == ()


def test_segment_weighted_all_ascii(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_weighted("restore backup procedure") == (
        ("restore", 3.0),
        ("backup", 3.0),
        ("procedure", 3.0),
    )


# ---------------------------------------------------------------------------
# segment_features
# ---------------------------------------------------------------------------

def test_segment_features_stopword_removal(segmenter: JiebaSegmenter) -> None:
    features = segmenter.segment_features("the backup policy")
    assert "the" not in features
    assert "backup" in features
    assert "policy" in features
    assert features == frozenset({"backup", "policy"})


def test_segment_features_stopword_only(segmenter: JiebaSegmenter) -> None:
    # When all tokens are stopwords the result is an empty frozenset.
    assert segmenter.segment_features("the the the") == frozenset()


def test_segment_features_empty(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_features("") == frozenset()


def test_segment_features_cjk_mixed(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_features("latex格式有什么要求") == frozenset(
        {"latex", "格式", "有", "什么", "要求"}
    )


def test_segment_features_casefolded(segmenter: JiebaSegmenter) -> None:
    assert segmenter.segment_features("The Backup") == frozenset({"backup"})


# ---------------------------------------------------------------------------
# CRITICAL: BM25 consistency contract.
# segment_for_fts(text).split() MUST equal list(segment_terms(text))
# for every golden input. If this breaks, FTS5 BM25 scoring is corrupted.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", _GOLDEN_INPUTS)
def test_consistency_for_fts_equals_terms_split(
    segmenter: JiebaSegmenter, text: str
) -> None:
    fts_terms = segmenter.segment_for_fts(text).split()
    segment_terms = list(segmenter.segment_terms(text))
    assert fts_terms == segment_terms
