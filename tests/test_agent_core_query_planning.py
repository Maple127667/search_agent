import json

from search_agent.agent_core.query_planning import (
    cjk_overlap_ratio,
    coerce_query_expansion_rules,
    expand_queries,
    is_low_signal_cjk_query_term,
    knowledge_expansion_terms,
    load_query_expansion_rules,
    looks_like_path_query,
    path_query_label,
    retrieval_query_terms,
    sanitize_retrieval_query,
    sanitize_retrieval_queries,
    term_in_text,
)


def test_sanitize_retrieval_query_filters_low_signal_terms_and_shortens_paths() -> None:
    assert sanitize_retrieval_query("src/search_agent/chat_agent.py") == "chat agent"
    assert sanitize_retrieval_query("RoboParty standard color value #2F80ED") == "RoboParty standard color value #2F80ED"
    assert sanitize_retrieval_queries(["A B", "a b", "", "src/app/main.ts"], limit=4) == ["A B", "main"]


def test_retrieval_query_terms_and_path_helpers() -> None:
    assert retrieval_query_terms("告诉我 RoboParty 标准色值 standard color") == ["roboparty", "标准色值", "standard", "color"]
    assert is_low_signal_cjk_query_term("我想知道") is True
    assert is_low_signal_cjk_query_term("标准色值") is False
    assert looks_like_path_query("docs/brand-standard.pdf") is True
    assert path_query_label("docs/brand-standard.pdf") == "brand standard"


def test_term_in_text_supports_cjk_overlap_for_long_terms() -> None:
    assert term_in_text("标准色值", "品牌规范里写了色值标准") is True
    assert cjk_overlap_ratio("标准色值", "品牌规范里写了色值标准") >= 0.72
    assert term_in_text("标准色值", "完全无关") is False


def test_expand_queries_uses_dynamic_terms_to_focus_project_map_items() -> None:
    project_map = {
        "relevant_symbols": [
            {"symbol": "apply_safety_limit", "source_path": "control.py", "summary": "safety limit"},
            {"symbol": "renderTheme", "source_path": "theme.ts", "summary": "theme token"},
        ],
        "relevant_paths": [
            {"source_path": "src/control.py", "summary": "safety limit controller"},
            {"source_path": "src/theme.ts", "summary": "theme standard color"},
        ],
    }

    queries = expand_queries(
        ["safety limit"],
        project_map=project_map,
        dynamic_terms=["safety"],
        knowledge_terms=["torque clamp"],
    )

    assert "safety limit" in queries
    assert "safety" in queries
    assert "torque clamp" in queries
    assert "apply_safety_limit" in queries
    assert any("apply_safety_limit" in query and "torque clamp" in query for query in queries)
    assert "rendertheme" not in {query.casefold() for query in queries}


def test_query_expansion_rules_load_from_dynamic_knowledge_area(tmp_path) -> None:
    root = tmp_path / "normalized"
    knowledge = root / "_agent_workspace" / "knowledge"
    knowledge.mkdir(parents=True)
    (knowledge / "query_expansions.json").write_text(
        json.dumps(
            {
                "query_expansions": [
                    {"triggers": ["robo"], "terms": ["robotics", "controller"]},
                    {"trigger": "unused", "terms": ["ignored"]},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    assert load_query_expansion_rules(root)[0]["terms"] == ["robotics", "controller"]
    assert knowledge_expansion_terms(root, "robo party") == ["robotics", "controller"]
    assert knowledge_expansion_terms(root, "nothing") == []


def test_coerce_query_expansion_rules_accepts_mapping_and_list_forms() -> None:
    assert coerce_query_expansion_rules({"alpha": ["beta"], "ignored": {"nested": True}}) == [
        {"triggers": ["alpha"], "terms": ["beta"]}
    ]
    assert coerce_query_expansion_rules([{"trigger": "a", "terms": ["b"]}, "bad"]) == [{"trigger": "a", "terms": ["b"]}]
