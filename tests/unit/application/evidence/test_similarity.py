from search_agent.adapters.segmentation import JiebaSegmenter
from search_agent.application.evidence.similarity import (
    jaccard_similarity,
    matched_query_terms,
    normalize_text,
)


def test_mixed_language_similarity_handles_case_punctuation_and_chinese_words() -> None:
    segmenter = JiebaSegmenter()

    # Latin normalization uses the regex fallback (casefold + word extraction).
    assert normalize_text(" Recovery, SNAPSHOT! ") == "recovery snapshot"

    # CJK similarity uses jieba word-level segmentation: "恢复 快照 流程" vs
    # "恢复 快照 步骤" → intersection {恢复, 快照}, union {恢复, 快照, 流程, 步骤} = 2/4.
    assert jaccard_similarity("恢复快照流程", "恢复快照步骤", segmenter) == 0.5

    # Word-level intersection of "如何 恢复 快照" and "恢复 快照 需要 校验".
    assert matched_query_terms("如何恢复快照", "恢复快照需要校验", segmenter) == ("快照", "恢复")

