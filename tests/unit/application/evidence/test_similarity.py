from search_agent.application.evidence.similarity import (
    jaccard_similarity,
    matched_query_terms,
    normalize_text,
)


def test_mixed_language_similarity_handles_case_punctuation_and_chinese_bigrams() -> None:
    assert normalize_text(" Recovery, SNAPSHOT! ") == "recovery snapshot"
    assert jaccard_similarity("恢复快照流程", "恢复快照步骤") > 0.4
    assert matched_query_terms("如何恢复快照", "恢复快照需要校验")

