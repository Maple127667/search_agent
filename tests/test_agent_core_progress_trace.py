from search_agent.agent_core.progress_trace import ToolProgressList, compact_progress_tool_call, compact_progress_value


def test_compact_progress_value_limits_large_dicts_lists_and_text() -> None:
    value = {
        "items": list(range(20)),
        "text": "x" * 500,
        **{f"k{index}": index for index in range(30)},
    }

    compacted = compact_progress_value(value, max_text=120)

    assert compacted["..."] == "truncated"
    assert len(compacted) == 25
    assert isinstance(compacted["items"], list)
    assert compacted["text"].endswith("…")


def test_tool_progress_list_emits_compacted_events_and_ignores_callback_errors() -> None:
    events: list[dict] = []
    progress = ToolProgressList(events.append)

    progress.append({"round": 0, "name": "select_entry", "args": {}, "result": {"text": "x" * 2000}})

    assert events[0]["type"] == "tool_call"
    assert events[0]["sequence"] == 1
    assert events[0]["tool_call"]["name"] == "select_entry"
    assert len(events[0]["tool_call"]["result"]["text"]) < 1400

    noisy = ToolProgressList(lambda _event: (_ for _ in ()).throw(RuntimeError("boom")))
    noisy.append({"round": 1, "name": "safe", "args": {}, "result": {}})
    assert noisy[0]["name"] == "safe"


def test_compact_progress_tool_call_shape() -> None:
    compacted = compact_progress_tool_call({"round": 3, "name": "retrieve", "args": {"query": "alpha"}, "result": {"hits": []}})

    assert compacted == {"round": 3, "name": "retrieve", "args": {"query": "alpha"}, "result": {"hits": []}}
