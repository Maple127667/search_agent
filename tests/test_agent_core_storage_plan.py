import json

from search_agent.agent_core.storage_plan import (
    fallback_storage_plan,
    plan_storage,
    safe_storage_relative_path,
)


class StoragePlanClient:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.messages = []

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.messages.append(messages)
        return json.dumps(self.response, ensure_ascii=False)


def test_fallback_storage_plan_classifies_preferences() -> None:
    plan = fallback_storage_plan("save_memory", {"tags": ["chat_memory"]}, "记住我喜欢吃火锅")

    assert plan["category"] == "preferences"
    assert plan["tags"] == ["preferences", "chat_memory"]
    assert plan["reason"] == "通用本地规则分类"


def test_plan_storage_uses_llm_category_and_redacts_sensitive_args() -> None:
    client = StoragePlanClient(
        {
            "category": "饮食偏好",
            "tags": ["food", "preference"],
            "reason": "用户表达了饮食偏好。",
        }
    )

    plan = plan_storage(
        "save_memory",
        {"content": "我喜欢吃火锅", "value": "sk-secret", "password": "pw", "tags": ["chat_memory"]},
        "记住我喜欢吃火锅",
        client=client,
    )

    payload = json.loads(client.messages[0][-1]["content"])
    assert "value" not in payload["args"]
    assert "password" not in payload["args"]
    assert plan["category"] == "饮食偏好"
    assert plan["tags"] == ["饮食偏好", "food", "preference", "preferences", "chat_memory"]


def test_plan_storage_preferred_category_overrides_unsafe_file_path() -> None:
    client = StoragePlanClient(
        {
            "category": "unsafe",
            "path": "../../evil.exe",
            "tags": ["report"],
            "reason": "test",
        }
    )

    plan = plan_storage(
        "save_file",
        {"content": "# 周报", "path": ""},
        "保存这份周报",
        client=client,
        preferred_category="周报资料",
    )

    assert plan["category"] == "周报资料"
    assert plan["path"].startswith("周报资料/")
    assert ".." not in plan["path"]
    assert plan["path"].endswith(".md")


def test_plan_storage_does_not_call_llm_for_secret() -> None:
    client = StoragePlanClient({"category": "should_not_be_used"})

    plan = plan_storage(
        "save_secret",
        {"name": "api", "value": "sk-secret"},
        "帮我记一下 api key 是 sk-secret",
        client=client,
    )

    assert client.messages == []
    assert plan["category"] == "api_keys"


def test_safe_storage_relative_path_blocks_escape_and_keeps_text_suffixes() -> None:
    assert safe_storage_relative_path("../secret.txt", default="notes/chat_note.md") == "notes/chat_note.md"
    assert safe_storage_relative_path("notes/item.json", default="notes/chat_note.md") == "notes/item.json"
    assert safe_storage_relative_path("notes/item", default="notes/chat_note.md") == "notes/item.md"
