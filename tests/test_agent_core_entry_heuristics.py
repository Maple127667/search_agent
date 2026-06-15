from search_agent.agent_core.entry_heuristics import (
    EntryHeuristicHooks,
    coerce_plan,
    conversation_system_prompt,
    fallback_conversation_response,
    heuristic_plan,
    is_conversation_request,
    is_greeting,
    is_pure_search_request,
    strip_command_words,
)


def _hooks() -> EntryHeuristicHooks:
    return EntryHeuristicHooks(
        looks_like_secret=lambda message: "sk-" in message,
        secret_name=lambda _message: "api_key",
        extract_secret=lambda message: message.split("is", 1)[-1].strip(),
        secret_scope=lambda _message: "general",
        extract_query_expansion=lambda message: {"triggers": ["imu"], "terms": ["inertial"]} if "alias imu" in message else None,
        memory_title=lambda _message: "记忆标题",
    )


def test_heuristic_plan_routes_secret_memory_file_and_knowledge_requests() -> None:
    assert heuristic_plan("my api key is sk-test", _hooks()) == {
        "action": "save_secret",
        "args": {"name": "api_key", "value": "sk-test", "scope": "general", "tags": ["secret"]},
    }
    assert heuristic_plan("alias imu to inertial", _hooks()) == {
        "action": "save_knowledge",
        "args": {"triggers": ["imu"], "terms": ["inertial"]},
    }
    assert heuristic_plan("请保存到 notes/today.md 内容", _hooks()) == {
        "action": "save_file",
        "args": {"path": "notes/today.md", "content": "请保存到 notes/today.md 内容", "tags": ["chat_saved"]},
    }
    assert heuristic_plan("记住我喜欢吃火锅", _hooks()) == {
        "action": "save_memory",
        "args": {"title": "记忆标题", "content": "记住我喜欢吃火锅", "kind": "note", "tags": ["chat_memory"]},
    }


def test_heuristic_plan_routes_chat_send_file_search_and_answer() -> None:
    assert heuristic_plan("你好", _hooks())["action"] == "conversation"
    assert heuristic_plan("发送文件 IMU 报告", _hooks()) == {"action": "send_file", "args": {"query": "IMU 报告"}}
    assert heuristic_plan("搜索 IMU 校准", _hooks()) == {"action": "search", "args": {"query": "IMU 校准"}}
    assert heuristic_plan("IMU 怎么校准？", _hooks()) == {"action": "answer", "args": {"question": "IMU 怎么校准？"}}


def test_coerce_plan_rejects_invalid_actions_and_prevents_noisy_search_routes() -> None:
    valid_actions = {"conversation", "answer", "search", "send_file", "save_memory", "save_file", "save_secret", "save_knowledge"}

    assert coerce_plan({"action": "unknown"}, "你好", _hooks(), valid_actions=valid_actions)["action"] == "conversation"
    assert coerce_plan({"action": "answer"}, "你好", _hooks(), valid_actions=valid_actions) == {
        "action": "conversation",
        "args": {"message": "你好"},
    }
    assert coerce_plan({"action": "search", "args": {"query": "IMU 怎么校准？"}}, "IMU 怎么校准？", _hooks(), valid_actions=valid_actions) == {
        "action": "answer",
        "args": {"question": "IMU 怎么校准？"},
    }


def test_conversation_and_search_helpers_preserve_entry_semantics() -> None:
    assert is_greeting("hello") is True
    assert is_conversation_request("你能做什么") is True
    assert is_conversation_request("根据文件总结一下") is False
    assert is_conversation_request("已上传文件：a.md") is False
    assert is_pure_search_request("搜索 IMU 校准") is True
    assert is_pure_search_request("搜索 IMU 怎么校准？") is False
    assert strip_command_words("帮我检索 IMU 标定") == "IMU 标定"


def test_conversation_prompt_and_fallback_response() -> None:
    assert "普通对话不需要调用检索工具" in conversation_system_prompt()
    assert fallback_conversation_response("你好").startswith("你好")
    assert "偏检索的文件助手" in fallback_conversation_response("你是谁")
    assert "基于文件证据" in fallback_conversation_response("随便聊聊")
