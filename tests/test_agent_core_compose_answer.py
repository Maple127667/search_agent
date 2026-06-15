import json

from search_agent.agent_core.compose_answer import (
    build_compose_answer_messages,
    compose_answer_payload,
    compose_answer_system_content,
)


def test_compose_answer_payload_includes_coverage_and_evidence_window() -> None:
    payload = compose_answer_payload(
        question="标准色值是什么？",
        analysis={"intent": "qa"},
        evidence=[{"source_path": "style.md", "span": "file_mirror", "text": "#7BA7FF"}],
        available_tools=[{"name": "read_file_mirrors"}],
        tool_response_format={"needs_tools": "boolean"},
        aggregation={"count": 1},
        coverage={"sufficient": True},
        read_only_checks={"commands": []},
        web_evidence=[{"title": "Spec", "url": "https://example.com"}],
        available_ranked_hits=3,
    )

    assert payload["evidence_window"] == {"provided": 1, "available_ranked_hits": 3}
    assert payload["coverage_state"]["sufficient"] is True
    assert payload["local_evidence"][0]["text"] == "#7BA7FF"
    assert payload["web_evidence"][0]["url"] == "https://example.com"


def test_compose_answer_system_content_preserves_tool_protocol_constraints() -> None:
    content = compose_answer_system_content(
        base_system_prompt="BASE_PROMPT",
        tool_protocol_text="TOOL_PROTOCOL",
    )

    assert content.startswith("BASE_PROMPT\n\nLegacy notes:")
    assert "coverage_state 是工具链对证据覆盖度的参考信号" in content
    assert "不要因为 coverage_state.should_continue 为 true 就自动请求工具" in content
    assert "不要为了满足 coverage_state 而额外请求工具" in content
    assert "如果你亲自判断证据确实不足" in content
    assert "不要把“需要打开某文件”写成最终答案" in content
    assert "TOOL_PROTOCOL" in content
    assert "简要回答/详细回答" in content


def test_build_compose_answer_messages_returns_strict_two_message_shape() -> None:
    messages = build_compose_answer_messages(
        question="解释 SearchToolTopic",
        analysis={"intent": "qa"},
        evidence=[{"source_path": "overview.md", "span": "L1", "text": "SearchToolTopic"}],
        available_tools=[{"name": "search_queries"}],
        tool_response_format={"tool_requests": []},
        base_system_prompt="BASE",
        tool_protocol_text="TOOLS",
        coverage={"should_continue": False},
    )

    assert [message["role"] for message in messages] == ["system", "user"]
    assert "BASE" in messages[0]["content"]
    assert "TOOLS" in messages[0]["content"]
    payload = json.loads(messages[1]["content"])
    assert payload["question"] == "解释 SearchToolTopic"
    assert payload["available_tools"] == [{"name": "search_queries"}]
    assert payload["coverage_state"] == {"should_continue": False}


def test_forced_final_compose_disables_tool_protocol() -> None:
    messages = build_compose_answer_messages(
        question="解释 SearchToolTopic",
        analysis={"intent": "qa"},
        evidence=[{"source_path": "overview.md", "span": "file_mirror", "text": "SearchToolTopic"}],
        available_tools=[{"name": "search_queries"}],
        tool_response_format={"tool_requests": []},
        base_system_prompt="BASE",
        tool_protocol_text="TOOLS",
        tools_enabled=False,
        stop_reason="compose_tool_round_budget_reached",
    )

    assert "TOOLS" not in messages[0]["content"]
    assert "禁止返回 JSON" in messages[0]["content"]
    payload = json.loads(messages[1]["content"])
    assert payload["tools_enabled"] is False
    assert payload["available_tools"] == []
    assert payload["tool_response_format"] == {}
    assert payload["tool_loop_stop_reason"] == "compose_tool_round_budget_reached"
