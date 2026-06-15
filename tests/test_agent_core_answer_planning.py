import json

from search_agent.agent_core.answer_planning import (
    AnalysisSignals,
    analyze_question,
    bootstrap_result_from_payload,
    build_analyze_question_messages,
    build_bootstrap_messages,
    build_plan_queries_messages,
    default_coverage_mode,
    fallback_analysis,
    normalize_analysis_payload,
    plan_queries,
)


class FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages = []

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.messages.append({"messages": messages, "max_tokens": max_tokens, "temperature": temperature})
        return self.response


def test_fallback_analysis_uses_signals_without_embedding_domain_bias() -> None:
    count = fallback_analysis(AnalysisSignals(count_question=True, guessed_subject="周报", guessed_unit="周"))
    listing = fallback_analysis(AnalysisSignals(file_inventory=True, guessed_subject="python files"))
    specific = fallback_analysis(AnalysisSignals(file_inventory=True, specific_evidence_lookup=True, guessed_subject="NeedleSymbol"))

    assert count["intent"] == "count"
    assert count["coverage_mode"] == "inventory"
    assert count["subject"] == "周报"
    assert listing["intent"] == "list"
    assert specific["intent"] == "qa"
    assert default_coverage_mode("summary", comparison_question=False) == "cross_file"
    assert default_coverage_mode("qa", comparison_question=True) == "comparison"


def test_normalize_analysis_payload_clamps_fields_and_validates_modes() -> None:
    normalized = normalize_analysis_payload(
        "Where is NeedleSymbol?",
        {
            "intent": "list",
            "subject": "",
            "unit": "",
            "needs_inventory": True,
            "coverage_mode": "unsupported",
            "evidence_goal": "x" * 400,
            "stop_when": "y" * 400,
        },
        signals=AnalysisSignals(
            specific_evidence_lookup=True,
            comparison_question=False,
            guessed_subject="NeedleSymbol",
            guessed_unit="",
        ),
    )

    assert normalized["intent"] == "qa"
    assert normalized["subject"] == "NeedleSymbol"
    assert normalized["coverage_mode"] == "direct"
    assert normalized["needs_inventory"] is False
    assert len(normalized["evidence_goal"]) == 300
    assert len(normalized["stop_when"]) == 300


def test_analyze_question_uses_client_messages_and_falls_back_on_invalid_json() -> None:
    client = FakeClient(json.dumps({"intent": "summary", "subject": "weekly", "coverage_mode": "cross_file"}))

    result = analyze_question(client, "summarize weekly reports", signals=AnalysisSignals(guessed_subject="fallback"))

    assert result["intent"] == "summary"
    assert result["subject"] == "weekly"
    assert client.messages[0]["max_tokens"] == 500
    assert "分析用户问题" in client.messages[0]["messages"][0]["content"]
    assert build_analyze_question_messages("Q")[1] == {"role": "user", "content": "Q"}

    fallback = analyze_question(FakeClient("not json"), "how many notes", signals=AnalysisSignals(count_question=True, guessed_subject="notes"))
    assert fallback["intent"] == "count"


def test_bootstrap_result_from_payload_normalizes_analysis_queries_and_tools() -> None:
    result = bootstrap_result_from_payload(
        "Explain ComposeToolTopic.",
        {
            "analysis": {"intent": "qa", "subject": "ComposeToolTopic", "coverage_mode": "direct"},
            "queries": ["ComposeToolTopic", "BridgeNeedle"],
            "needs_tools": True,
            "initial_tools": [
                {"tool": "read_file_mirrors", "paths": ["impl/compose.md"], "reason": "read target"},
                {"tool": "search_queries", "queries": ["BridgeNeedle"], "reason": "follow clue"},
            ],
        },
        signals=AnalysisSignals(guessed_subject="fallback"),
        extra_queries=["compose tool"],
    )

    assert result["analysis"]["subject"] == "ComposeToolTopic"
    assert result["queries"] == ["Explain ComposeToolTopic.", "ComposeToolTopic", "BridgeNeedle", "compose tool"]
    assert result["tool_decision"]["needs_tools"] is True
    assert [item["tool"] for item in result["tool_decision"]["tool_requests"]] == ["read_file_mirrors", "search_queries"]


def test_build_bootstrap_messages_contains_context_and_tool_contract() -> None:
    messages = build_bootstrap_messages("问题", conversation_context={"last_user": "上一问"})
    payload = json.loads(messages[1]["content"])

    assert [item["role"] for item in messages] == ["system", "user"]
    assert "Agent bootstrap planner" in messages[0]["content"]
    assert payload["question"] == "问题"
    assert payload["conversation_context"]["last_user"] == "上一问"
    assert any(item["name"] == "read_file_mirrors" for item in payload["available_tools"])


def test_plan_queries_uses_llm_queries_or_fallback() -> None:
    client = FakeClient(json.dumps({"queries": ["brand standard", "color #hex"]}))

    queries = plan_queries(
        client,
        "What is the brand color?",
        analysis={"subject": "brand"},
        fallback_queries=["fallback"],
        extra_queries=["brand color"],
    )

    assert queries == ["What is the brand color?", "brand", "brand standard", "color #hex", "brand color"]
    assert client.messages[0]["max_tokens"] == 600
    assert "生成 3-6 个检索 query" in client.messages[0]["messages"][0]["content"]
    user_payload = json.loads(build_plan_queries_messages("Q", analysis={"intent": "qa"})[1]["content"])
    assert user_payload == {"question": "Q", "analysis": {"intent": "qa"}}

    fallback = plan_queries(FakeClient("not json"), "Q", analysis={}, fallback_queries=["Q", "fallback"])
    assert fallback == ["Q", "fallback"]
