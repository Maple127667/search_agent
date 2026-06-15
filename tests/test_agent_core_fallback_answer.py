from search_agent.agent_core.fallback_answer import (
    asks_definition_location,
    asks_code_snippet,
    asks_location,
    asks_reference_location,
    code_fence_language,
    compose_count_fallback,
    compose_direct_table_fallback,
    compose_fallback_answer,
    compose_file_inventory_fallback,
    compose_generic_fallback_answer,
    compose_line_range_fallback,
    compose_symbol_inventory_fallback,
    config_key_values,
    extract_markdown_table_answer,
    fallback_code_snippet,
    fallback_comparison_answer,
    fallback_config_answer,
    fallback_direct_answer,
    FallbackAnswerHooks,
    fallback_hit_location,
    fallback_reference_location,
    fallback_symbol_location,
    markdown_tables,
    reference_terms,
    select_fallback_snippet,
    table_aggregate_mode,
    is_manifest_like_hit,
    trim_code_snippet,
)
from search_agent.retrieval import SearchHit


def _hit(
    text: str,
    *,
    source_path: str = "app.py",
    normalized_path: str = "app.py.md",
    evidence_type: str = "runtime_code",
    span: str = "L1-L3",
) -> SearchHit:
    return SearchHit(
        chunk_id="hit",
        source_path=source_path,
        normalized_path=normalized_path,
        span=span,
        text=text,
        summary="summary",
        tags=[],
        evidence_type=evidence_type,
        score=100,
        reason="test",
    )


def test_fallback_code_snippet_returns_fenced_code_for_code_question() -> None:
    hit = _hit("def apply_action(cmd):\n    return cmd\n")

    answer = fallback_code_snippet("show apply_action implementation", [hit])

    assert answer.startswith("代码片段")
    assert "```python" in answer
    assert "def apply_action" in answer


def test_asks_code_snippet_and_language_helpers() -> None:
    assert asks_code_snippet("给我看这个函数源码") is True
    assert asks_code_snippet("普通问题") is False
    assert code_fence_language("app.tsx") == "tsx"
    assert code_fence_language("README.md") == "markdown"
    assert trim_code_snippet("\n".join(str(index) for index in range(30))).endswith("...")


def test_config_key_values_flattens_json_and_line_pairs() -> None:
    text = '{"model":{"name":"reasoner"},"enabled":true}\nplain_key = plain_value'

    pairs = config_key_values(text)

    assert ("model.name", "reasoner") in pairs
    assert ("enabled", "True") in pairs
    assert ("plain_key", "plain_value") in pairs


def test_fallback_config_answer_skips_manifest_source_fields() -> None:
    manifest = _hit(
        '{"source_path":"private.md","normalized_path":"private.md.md"}',
        source_path="_agent_workspace/uploads/originals/private.md.manifest.json",
        normalized_path="_agent_workspace/uploads/originals/private.md.manifest.json",
        evidence_type="config",
    )
    config = _hit("token = local-dev-token", source_path="settings.env", normalized_path="settings.env.md", evidence_type="config")

    answer = fallback_config_answer("token source_path", [manifest, config], {"token", "source_path"})

    assert is_manifest_like_hit(manifest) is True
    assert "source_path" not in answer
    assert "`token` = `local-dev-token`" in answer


def test_fallback_direct_answer_prefers_path_mentioned_table_hit() -> None:
    first = _hit(
        "| Name | Location |\n| --- | --- |\n| Bearing | Shelf-A |\n",
        source_path="old.csv",
        evidence_type="data",
    )
    mentioned = _hit(
        "| Name | Location |\n| --- | --- |\n| Bearing | Shelf-Q |\n",
        source_path="inventory.csv",
        evidence_type="data",
    )

    answer = fallback_direct_answer(
        "What Location does Bearing list in inventory.csv?",
        [first, mentioned],
        path_mentioned=lambda source_path: source_path == "inventory.csv",
        table_answer=lambda question, text: extract_markdown_table_answer(
            question,
            text,
            keyword_terms=["location", "bearing"],
        ),
    )

    assert answer == "Location = Shelf-Q（证据：inventory.csv L1-L3）"


def test_fallback_comparison_answer_requires_comparison_and_two_sources() -> None:
    hits = [
        _hit("alpha config A", source_path="a.md", evidence_type="doc"),
        _hit("beta config B", source_path="b.md", evidence_type="doc"),
        _hit("extra config C", source_path="b.md", evidence_type="doc"),
    ]

    assert fallback_comparison_answer("compare", hits[:1], asks_comparison_question=lambda question: True) == ""
    assert fallback_comparison_answer("tell me", hits, asks_comparison_question=lambda question: False) == ""

    answer = fallback_comparison_answer("compare", hits, asks_comparison_question=lambda question: True)

    assert answer.startswith("Comparison evidence:")
    assert "- `a.md` L1-L3: alpha config A" in answer
    assert "- `b.md` L1-L3: beta config B" in answer


def test_select_fallback_snippet_uses_first_non_empty_provider() -> None:
    hit = _hit("body", source_path="a.md")
    calls: list[str] = []

    snippet = select_fallback_snippet(
        "question",
        [hit],
        [
            lambda question, hits: calls.append("first") or "",
            lambda question, hits: calls.append("second") or "selected",
            lambda question, hits: calls.append("third") or "ignored",
        ],
    )

    assert snippet == "selected"
    assert calls == ["first", "second"]
    assert select_fallback_snippet("question", [], [lambda question, hits: "unused"]) == ""


def test_fallback_reference_location_reports_call_site_not_definition_or_import() -> None:
    hit = _hit(
        "from app import apply_action\n"
        "\n"
        "def apply_action(cmd):\n"
        "    return cmd\n"
        "\n"
        "result = apply_action(command)\n",
        source_path="test_app.py",
        span="L10-L15",
    )

    answer = fallback_reference_location("Where is apply_action called?", [hit], english_stopwords={"where", "is"})

    assert "`test_app.py` L15: `result = apply_action(command)`" in answer
    assert "L10" not in answer
    assert "L12" not in answer


def test_fallback_symbol_location_uses_symbol_index_and_cited_sources() -> None:
    hit = _hit("def apply_action(cmd):\n    return cmd\n", source_path="app.py", span="L20-L21")
    project_map = {
        "relevant_symbols": [
            {"symbol": "unrelated", "source_path": "other.py", "line": 4},
            {"symbol": "apply_action", "source_path": "app.py", "line": 20},
        ]
    }

    answer = fallback_symbol_location(
        "Where is apply_action defined?",
        project_map,
        [hit],
        keyword_terms=["apply_action"],
    )

    assert answer == "`apply_action` 定义在 `app.py` L20（证据：symbol index + cited chunk）"


def test_fallback_hit_location_skips_manifest_like_hits() -> None:
    manifest = _hit(
        "manifest",
        source_path="_agent_workspace/uploads/a.manifest.json",
        normalized_path="_agent_workspace/uploads/a.manifest.json",
    )
    code = _hit("body", source_path="app.py", span="L3-L4")

    answer = fallback_hit_location("在哪个文件？", [manifest, code])

    assert answer == "最相关证据在 `app.py` L3-L4 [runtime_code]"


def test_reference_and_location_intent_helpers_keep_legacy_semantics() -> None:
    assert asks_reference_location("Where is apply_action called?") is True
    assert asks_definition_location("Where is apply_action called?") is False
    assert asks_definition_location("Where is apply_action defined?") is True
    assert asks_location("exactly 哪个文件第几行？") is True
    assert reference_terms("Where exactly is apply_action called?", english_stopwords={"where", "is"}) == [
        "apply_action"
    ]


def test_extract_markdown_table_answer_returns_requested_column_value() -> None:
    table = (
        "| Part | Count | Location |\n"
        "| --- | --- | --- |\n"
        "| Bearing | 8 | Shelf-A |\n"
        "| Controller | 2 | Shelf-B |\n"
    )

    answer = extract_markdown_table_answer(
        "What Location does Bearing list?",
        table,
        keyword_terms=["location", "bearing"],
    )

    assert answer == "Location = Shelf-A"


def test_extract_markdown_table_answer_handles_aggregates() -> None:
    table = (
        "| Task | Hours |\n"
        "| --- | --- |\n"
        "| Build | 3 |\n"
        "| Test | 5 |\n"
    )

    total = extract_markdown_table_answer("sum Hours", table, keyword_terms=["sum", "hours"])
    highest = extract_markdown_table_answer("highest Hours", table, keyword_terms=["highest", "hours"])
    count = extract_markdown_table_answer("how many rows", table, keyword_terms=["how", "many", "rows"])

    assert total == "Hours total = 8"
    assert highest == "Task = Test; Hours = 5"
    assert count == "rows = 2"


def test_markdown_tables_parses_pipe_tables_only_once() -> None:
    text = (
        "before\n"
        "| Name | Value |\n"
        "| --- | --- |\n"
        "| Alpha | 1 |\n"
        "| Beta | 2 |\n"
        "after\n"
    )

    tables = markdown_tables(text)

    assert tables == [(["Name", "Value"], [["Alpha", "1"], ["Beta", "2"]])]
    assert table_aggregate_mode("平均 value") == "average"


def test_compose_count_fallback_includes_items_evidence_and_read_only_summary() -> None:
    hit = _hit("Week 1 summary", source_path="weekly.md", evidence_type="doc", span="L1-L2")
    answer = compose_count_fallback(
        "我一共有几周的周报？",
        [hit],
        ["周报", "weekly"],
        {"subject": "周报", "unit": "周"},
        {
            "count": 1,
            "method": "按周标记去重计数",
            "items": [{"label": "第1周", "source_path": "weekly.md", "line": 1, "text": "Week 1 summary"}],
        },
        read_only_checks={"commands": [{"exit_code": 0}, {"exit_code": 1}]},
    )

    assert "确认 1 周周报相关证据" in answer
    assert "第1周 - `weekly.md` L1" in answer
    assert "只读验证：执行 2 个安全只读检查，1 个返回命中或目录结果" in answer


def test_compose_direct_table_fallback_includes_answer_citations_and_diagnostics() -> None:
    hit = _hit("Rows\nLocation = Shelf-Q", source_path="inventory.csv", evidence_type="data", span="L1-L4")

    answer = compose_direct_table_fallback(
        "What Location does Bearing list?",
        "Location = Shelf-Q（证据：inventory.csv L1-L4）",
        [hit],
        ["bearing", "location"],
        read_only_checks={"commands": [{"exit_code": 0}, {"exit_code": 2}]},
        llm_error="model offline",
    )

    assert "Location = Shelf-Q（证据：inventory.csv L1-L4）" in answer
    assert "检索轮次：2；命中证据：1 条。" in answer
    assert "1. `inventory.csv` L1-L4 [data]：Rows Location = Shelf-Q" in answer
    assert "LLM 错误：model offline" in answer
    assert "只读验证：执行 2 个安全只读检查，1 个返回命中或目录结果" in answer


def test_compose_generic_fallback_answer_includes_top_snippet_web_and_diagnostics() -> None:
    hit = _hit("Detailed local evidence for fallback", source_path="notes.md", evidence_type="doc", span="L4-L5")

    answer = compose_generic_fallback_answer(
        "这个问题是什么？",
        [hit],
        ["query-a", "query-b"],
        top_snippet="这是已选中的核心证据",
        web_results=[{"title": "External", "url": "https://example.test"}],
        read_only_checks={"commands": [{"exit_code": 0}, {"exit_code": 1}]},
        llm_error="offline",
    )

    assert "检索轮次：2；命中证据：1 条。" in answer
    assert "回答 LLM 当前不可用" in answer
    assert "LLM 错误：offline" in answer
    assert "根据最相关证据，这是已选中的核心证据" in answer
    assert "1. `notes.md` L4-L5 [doc]：Detailed local evidence for fallback" in answer
    assert "1. External - https://example.test" in answer
    assert "只读验证：执行 2 个安全只读检查，1 个返回命中或目录结果" in answer
    assert "启用 LLM 后" in answer


def test_compose_generic_fallback_answer_states_insufficient_evidence_without_hits() -> None:
    answer = compose_generic_fallback_answer("Where is MissingThing defined?", [], ["MissingThing"])

    assert "命中证据：0 条" in answer
    assert "我没有找到足够证据" in answer


def test_compose_fallback_answer_routes_count_table_answer_before_count_formatter() -> None:
    hit = _hit("table body", source_path="inventory.csv", evidence_type="data", span="L1-L4")

    answer = compose_fallback_answer(
        "internal question",
        [hit],
        ["count"],
        hooks=FallbackAnswerHooks(
            direct_answer=lambda question, hits: "Count total = 10（证据：inventory.csv L1-L4）",
            looks_like_table_aggregate_question=lambda question: True,
            snippet_providers=[],
        ),
        analysis={"intent": "count"},
        aggregation={"count": 1, "subject": "files"},
        display_question="visible question",
    )

    assert "visible question" in answer
    assert "Count total = 10（证据：inventory.csv L1-L4）" in answer
    assert "当前索引里能确认" not in answer


def test_compose_fallback_answer_routes_generic_snippet_and_web_results() -> None:
    hit = _hit("fallback body", source_path="notes.md", evidence_type="doc", span="L2-L3")

    answer = compose_fallback_answer(
        "visible question",
        [hit],
        ["query"],
        hooks=FallbackAnswerHooks(
            direct_answer=lambda question, hits: "",
            looks_like_table_aggregate_question=lambda question: False,
            snippet_providers=[lambda question, hits: "provider snippet"],
        ),
        web_results=[{"title": "Web", "url": "https://example.test"}],
    )

    assert "根据最相关证据，provider snippet" in answer
    assert "1. Web - https://example.test" in answer


def test_compose_fallback_answer_routes_inventory_modes() -> None:
    file_answer = compose_fallback_answer(
        "列文件",
        [],
        ["files"],
        hooks=FallbackAnswerHooks(
            direct_answer=lambda question, hits: "",
            looks_like_table_aggregate_question=lambda question: False,
            snippet_providers=[],
        ),
        analysis={"intent": "list"},
        aggregation={"mode": "file_inventory", "filter": "*.md", "files": [], "count": 0},
    )

    assert "我按文件清单工具检索了这个问题" in file_answer


def test_compose_line_range_fallback_uses_code_fence_language() -> None:
    hit = _hit("print('x')", source_path="app.py", span="L2-L3")
    answer = compose_line_range_fallback(
        "读取 app.py 2-3 行",
        [hit],
        {
            "source_path": "app.py",
            "ranges": [
                {
                    "source_path": "app.py",
                    "span": "L2-L3",
                    "evidence_type": "runtime_code",
                    "text": "print('x')",
                }
            ],
        },
    )

    assert "```python" in answer
    assert "print('x')" in answer
    assert "可引用证据" in answer


def test_compose_file_inventory_fallback_lists_matching_files_and_evidence() -> None:
    hit = _hit("readme body", source_path="README.md", evidence_type="doc", span="file")
    answer = compose_file_inventory_fallback(
        "列出 md 文件",
        [hit],
        {
            "filter": "*.md",
            "count": 1,
            "files": [{"source_path": "README.md", "span": "file", "evidence_type": "doc"}],
        },
    )

    assert "共找到 1 个文件" in answer
    assert "1. `README.md` file [doc]" in answer
    assert "`README.md` file [doc]：readme body" in answer


def test_compose_symbol_inventory_fallback_lists_symbols() -> None:
    hit = _hit("def apply_action(): pass", source_path="app.py", evidence_type="runtime_code", span="L3")
    answer = compose_symbol_inventory_fallback(
        "列出函数",
        [hit],
        {
            "filter": "function",
            "count": 1,
            "symbols": [{"symbol": "apply_action", "kind": "function", "source_path": "app.py", "line": 3}],
        },
    )

    assert "共找到 1 个符号" in answer
    assert "`apply_action` (function) - `app.py` L3" in answer
    assert "`app.py` L3 [runtime_code]：def apply_action(): pass" in answer
