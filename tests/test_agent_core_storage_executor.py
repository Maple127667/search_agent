import json
from pathlib import Path

from search_agent.agent_core.storage_executor import execute_storage_action
from search_agent.indexer import INDEX_FILENAME


def test_execute_storage_action_saves_memory_and_rebuilds_index(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()

    result = execute_storage_action(
        normalized,
        "save_memory",
        {"title": "饮食偏好", "content": "我喜欢吃火锅", "tags": ["chat_memory"]},
        "记住我喜欢吃火锅",
        {"category": "饮食偏好", "tags": ["food"]},
    )

    assert result is not None
    assert result.primary_tool == "save_memory"
    assert result.rebuilt_index is True
    assert result.message == "已保存为长期记忆。"
    assert result.item["category"] == "饮食偏好"
    assert (normalized / result.item["path"]).exists()
    assert (normalized / INDEX_FILENAME).exists()


def test_execute_storage_action_saves_agent_file_from_plan(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()

    result = execute_storage_action(
        normalized,
        "save_file",
        {"content": "# 周报\n\n完成检索优化。"},
        "保存周报",
        {"path": "周报资料/weekly.md", "tags": ["weekly"]},
    )

    assert result is not None
    assert result.primary_tool == "save_file"
    assert result.rebuilt_index is True
    assert result.item["path"] == "_agent_workspace/files/周报资料/weekly.md"
    assert (normalized / result.item["path"]).read_text(encoding="utf-8").startswith("# 周报")


def test_execute_storage_action_saves_query_expansion(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()

    result = execute_storage_action(
        normalized,
        "save_knowledge",
        {"triggers": ["夹爪"], "terms": ["gripper"], "note": "用户教授的检索扩展"},
        "以后把夹爪当作 gripper 搜索",
        {},
    )

    assert result is not None
    assert result.primary_tool == "save_query_expansion"
    assert result.rebuilt_index is True
    data = json.loads((normalized / result.item["path"]).read_text(encoding="utf-8"))
    assert data["query_expansions"][0]["triggers"] == ["夹爪"]
    assert data["query_expansions"][0]["terms"] == ["gripper"]


def test_execute_storage_action_saves_secret_without_indexing_value(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()

    result = execute_storage_action(
        normalized,
        "save_secret",
        {"name": "api", "value": "sk-testsecret123456", "tags": ["secret"]},
        "帮我记一下 api key 是 sk-testsecret123456",
        {"category": "api_keys", "tags": ["api_keys"]},
    )

    assert result is not None
    assert result.primary_tool == "save_secret"
    assert result.rebuilt_index is False
    assert result.item["name"] == "api"
    assert "value" not in result.item
    assert "masked_value" in result.item
    assert not (normalized / INDEX_FILENAME).exists()


def test_execute_storage_action_ignores_non_storage_action(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()

    assert execute_storage_action(normalized, "answer", {}, "你好", {}) is None
