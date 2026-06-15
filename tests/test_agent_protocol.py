from search_agent.agent_protocol import (
    AGENT_TOOL_NAMES,
    ENTRY_TOOL_NAMES,
    agent_tool_request_key,
    append_entry_tool_executed,
    clean_tool_requested_path,
    entry_plan_from_tool_response,
    entry_tool_request_payload,
    parse_agent_tool_requests,
    parse_json_object,
    redact_args,
    tool_request_from_text,
)
from search_agent.secrets import redact_secret_text


def test_entry_tool_request_payload_redacts_secret_values() -> None:
    payload = entry_tool_request_payload("save_secret", {"name": "api", "value": "sk-secret123", "scope": "local"})

    assert payload["tool_requests"][0]["tool"] == "save_secret"
    assert payload["tool_requests"][0]["read_only"] is False
    assert payload["tool_requests"][0]["arguments"]["value"] == "***"
    assert "sk-secret123" not in str(payload)


def test_redact_secret_text_masks_secret_like_values() -> None:
    text = redact_secret_text("帮我记一下 apikey 是 sk-secret123456")

    assert "sk-secret123456" not in text
    assert text.startswith("帮我记一下 apikey 是 sk-s")


def test_parse_json_object_accepts_plain_and_fenced_json() -> None:
    assert parse_json_object('{"ok": true}') == {"ok": True}
    assert parse_json_object("""```json
    {"ok": true}
    ```""") == {"ok": True}


def test_tool_request_from_text_ignores_natural_language_and_bad_json() -> None:
    assert tool_request_from_text("请直接回答。") == {}
    assert tool_request_from_text("{not json") == {}


def test_tool_request_from_text_normalizes_json_requests() -> None:
    decision = tool_request_from_text(
        '{"needs_tools": true, "reason": "need file", '
        '"tool_requests": [{"tool": "read_file_mirrors", "paths": ["./docs/spec.md"]}]}'
    )

    assert decision == {
        "needs_tools": True,
        "reason": "need file",
        "tool_requests": [{"tool": "read_file_mirrors", "paths": ["docs/spec.md"], "reason": ""}],
    }


def test_tool_request_from_text_accepts_fenced_json_and_message_fallback() -> None:
    decision = tool_request_from_text(
        """```json
        {"message": "search it", "tool_requests": [{"tool": "search_queries", "query": "alpha"}]}
        ```"""
    )

    assert decision["reason"] == "search it"
    assert decision["tool_requests"] == [{"tool": "search_queries", "queries": ["alpha"], "reason": ""}]


def test_tool_request_from_text_requires_valid_tool_requests() -> None:
    assert tool_request_from_text('{"needs_tools": true, "reason": "empty", "tool_requests": []}') == {}
    assert tool_request_from_text('{"needs_tools": true, "tool_requests": [{"tool": "unknown"}]}') == {}


def test_entry_plan_accepts_tool_request_schema() -> None:
    plan = entry_plan_from_tool_response(
        {
            "needs_tools": True,
            "tool_requests": [
                {
                    "tool": "save_memory",
                    "arguments": {"title": "preference", "content": "likes compact protocols"},
                    "reason": "durable user preference",
                }
            ],
        }
    )

    assert plan == {"action": "save_memory", "args": {"title": "preference", "content": "likes compact protocols"}}


def test_entry_tool_execution_event_omits_secret_value() -> None:
    calls: list[dict] = []

    append_entry_tool_executed(
        calls,
        "save_secret",
        {"path": "_agent_workspace/secrets/openai.json", "value": "sk-secret123", "masked_value": "sk-s..."},
    )

    assert calls[0]["name"] == "agent_entry_tool_executed"
    assert calls[0]["result"]["tool"] == "save_secret"
    assert "value" not in calls[0]["result"]["result"]
    assert "sk-secret123" not in str(calls)


def test_protocol_tool_lists_cover_expected_single_model_tools() -> None:
    assert {"conversation", "answer", "search", "send_file", "save_memory", "save_file", "save_secret", "save_knowledge"}.issubset(
        set(ENTRY_TOOL_NAMES)
    )
    assert {"collect_evidence", "search_queries", "read_file_mirrors", "read_source_files", "web_search"}.issubset(
        set(AGENT_TOOL_NAMES)
    )
    assert redact_args({"value": "secret", "other": "visible"}) == {"value": "***", "other": "visible"}


def test_agent_tool_request_parser_cleans_and_limits_tools() -> None:
    requests = parse_agent_tool_requests(
        {
            "needs_tools": True,
            "tool_requests": [
                {"tool": "read_file_mirrors", "paths": ["`docs/a.md`", "../secret.md", "source://docs/a.md"]},
                {"tool": "read_source_files", "path": "src\\main.py"},
                {"tool": "search_queries", "query": ["alpha", "alpha", "beta"]},
                {"tool": "collect_evidence", "terms": ["overview"]},
                {"tool": "web_search", "queries": ["public term", "public term", "other public term"]},
            ],
        }
    )

    assert requests == [
        {"tool": "read_file_mirrors", "paths": ["docs/a.md"], "reason": ""},
        {"tool": "read_source_files", "paths": ["src/main.py"], "reason": ""},
        {"tool": "search_queries", "queries": ["alpha", "beta"], "reason": ""},
        {"tool": "collect_evidence", "queries": ["overview"], "reason": ""},
    ]


def test_agent_tool_request_parser_allows_web_search_within_request_limit() -> None:
    requests = parse_agent_tool_requests(
        {
            "tool_requests": [
                {"tool": "search_queries", "query": "one"},
                {"tool": "search_queries", "query": "two"},
                {"tool": "search_queries", "query": "three"},
                {"tool": "web_search", "queries": ["public fact"]},
            ]
        }
    )

    assert requests[-1] == {"tool": "web_search", "queries": ["public fact"], "reason": ""}


def test_tool_requested_path_and_request_key_are_stable() -> None:
    assert clean_tool_requested_path("`source://src\\agent.py`,") == "src/agent.py"
    assert clean_tool_requested_path("../outside.txt") == ""
    assert agent_tool_request_key(
        [
            {"tool": "search_queries", "queries": ["beta", "alpha"]},
            {"tool": "read_file_mirrors", "paths": ["docs/a.md"]},
        ]
    ) == ("read_file_mirrors,search_queries", ("alpha", "beta", "docs/a.md"))
