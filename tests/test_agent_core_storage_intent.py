from search_agent.agent_core.storage_intent import (
    extract_query_expansion,
    looks_like_query_expansion_instruction,
    split_query_terms,
)


def test_extract_query_expansion_from_chinese_mapping() -> None:
    parsed = extract_query_expansion("以后把 夹爪 当作 gripper 搜索")

    assert parsed == {
        "triggers": ["夹爪"],
        "terms": ["gripper"],
        "note": "以后把 夹爪 当作 gripper 搜索",
    }


def test_extract_query_expansion_from_arrow_syntax() -> None:
    parsed = extract_query_expansion("query expansion: imu, 惯导 -> inertial measurement unit / IMU")

    assert parsed is not None
    assert parsed["triggers"] == ["imu", "惯导"]
    assert parsed["terms"] == ["inertial measurement unit", "IMU"]


def test_query_expansion_does_not_capture_secret_message() -> None:
    message = "把 api key 当作 sk-secret123456 搜索"

    assert looks_like_query_expansion_instruction(message) is False
    assert extract_query_expansion(message) is None


def test_split_query_terms_dedupes_and_trims_suffix() -> None:
    terms = split_query_terms(" gripper, gripper，夹爪 来检索 ")

    assert terms == ["gripper", "夹爪"]
