from __future__ import annotations

from search_agent.agent_core.entry_router import route_entry_with_llm
from search_agent.agent_protocol import EntryIntent, entry_plan_from_tool_response, intent_for_legacy_action


class HighLevelRouteClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages = []

    def chat(self, messages, *, max_tokens: int = 1024, temperature: float = 0.2) -> str:
        self.messages.append(messages)
        return self.response


def test_high_level_local_answer_request_maps_to_legacy_answer_action() -> None:
    plan = entry_plan_from_tool_response(
        {
            "needs_tools": True,
            "tool_requests": [
                {
                    "tool": "local_answer_request",
                    "arguments": {"mode": "answer"},
                    "reason": "needs local files",
                }
            ],
        },
        message="Where is the controller documented?",
    )

    assert plan["action"] == "answer"
    assert plan["args"]["question"] == "Where is the controller documented?"
    assert intent_for_legacy_action(plan["action"]) == EntryIntent.LOCAL_ANSWER_REQUEST


def test_high_level_store_request_maps_to_legacy_store_action() -> None:
    plan = entry_plan_from_tool_response(
        {
            "needs_tools": True,
            "tool_requests": [
                {
                    "tool": "store_request",
                    "arguments": {"kind": "secret"},
                    "reason": "user wants to store a token",
                }
            ],
        },
        message="remember my api key is sk-test",
    )

    assert plan["action"] == "save_secret"
    assert plan["args"]["content"] == "remember my api key is sk-test"
    assert intent_for_legacy_action(plan["action"]) == EntryIntent.STORE_REQUEST


def test_direct_chat_can_be_expressed_without_a_tool_request() -> None:
    plan = entry_plan_from_tool_response(
        {"needs_tools": False, "reason": "direct chat"},
        message="hello",
    )

    assert plan == {"action": "conversation", "args": {"message": "hello"}}


def test_entry_router_prefers_high_level_tools_but_returns_legacy_compatible_action() -> None:
    client = HighLevelRouteClient(
        '{"needs_tools":true,"tool_requests":[{"tool":"local_answer_request","arguments":{"mode":"send_file","query":"weekly"},"reason":"file lookup"}]}'
    )

    plan = route_entry_with_llm(client, "send me the weekly report")

    assert plan == {"action": "send_file", "args": {"mode": "send_file", "query": "weekly"}}
    assert "local_answer_request|store_request" in client.messages[0][0]["content"]
