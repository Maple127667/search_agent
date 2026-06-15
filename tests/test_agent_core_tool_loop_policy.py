from search_agent.agent_core.tool_loop_policy import agent_tool_round_limit, supplement_round_limit


def test_supplement_round_limit_expands_for_cross_file_or_many_missing_sources() -> None:
    assert supplement_round_limit({"missing_sources": [str(index) for index in range(12)]}, {"coverage_mode": "direct"}) == 6
    assert supplement_round_limit({"missing_sources": []}, {"coverage_mode": "cross_file"}) == 6
    assert supplement_round_limit({"missing_sources": [str(index) for index in range(6)]}, {"intent": "qa"}) == 5
    assert supplement_round_limit({"missing_sources": []}, {"intent": "summary"}) == 5
    assert supplement_round_limit({"missing_sources": ["a", "b"]}, {"intent": "qa"}) == 4
    assert supplement_round_limit({"missing_sources": []}, {"coverage_mode": "comparison"}) == 4
    assert supplement_round_limit({"missing_sources": []}, {"intent": "qa"}) == 3


def test_agent_tool_round_limit_is_budget_policy_not_sufficiency_gate() -> None:
    assert agent_tool_round_limit(
        stage="compose",
        coverage={"should_continue": False, "missing_sources": []},
        analysis={"intent": "qa", "coverage_mode": "direct"},
    ) == 4
    assert agent_tool_round_limit(
        stage="compose",
        coverage={"should_continue": True, "missing_sources": [str(index) for index in range(12)]},
        analysis={"intent": "qa", "coverage_mode": "direct"},
    ) == 6
    assert agent_tool_round_limit(
        stage="entry",
        coverage={"missing_sources": [str(index) for index in range(6)]},
        analysis={"intent": "list"},
    ) == 5
