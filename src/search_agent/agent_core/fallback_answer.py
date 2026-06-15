from __future__ import annotations

import configparser
from dataclasses import dataclass
import json
from pathlib import Path
import re
import tomllib
from typing import Any
from typing import Callable

from ..retrieval import SearchHit
from .line_range import strict_span_start_line as span_start_line


PathMentionPredicate = Callable[[str], bool]
TableAnswerExtractor = Callable[[str, str], str]
ComparisonPredicate = Callable[[str], bool]
FallbackSnippetProvider = Callable[[str, list[SearchHit]], str]
DirectAnswerProvider = Callable[[str, list[SearchHit]], str]
TableAggregatePredicate = Callable[[str], bool]


@dataclass(frozen=True, slots=True)
class FallbackAnswerHooks:
    direct_answer: DirectAnswerProvider
    looks_like_table_aggregate_question: TableAggregatePredicate
    snippet_providers: list[FallbackSnippetProvider]


def fallback_code_snippet(question: str, hits: list[SearchHit]) -> str:
    if not asks_code_snippet(question):
        return ""
    for hit in hits[:8]:
        if hit.evidence_type not in {"runtime_code", "test", "config"}:
            continue
        text = hit.text.strip()
        if not text:
            continue
        language = code_fence_language(hit.source_path)
        return f"代码片段（证据：{hit.source_path} {hit.span}）：\n```{language}\n{trim_code_snippet(text)}\n```"
    return ""


def asks_code_snippet(question: str) -> bool:
    lowered = question.casefold()
    if re.search(r"\b(implementation|implement|source|snippet|code|function|class|method)\b", lowered):
        return True
    return any(marker in lowered for marker in ("实现", "源码", "代码", "函数", "方法", "类", "片段", "给我看"))


def code_fence_language(source_path: str) -> str:
    suffix = Path(source_path).suffix.casefold().lstrip(".")
    return {
        "py": "python",
        "js": "javascript",
        "jsx": "jsx",
        "ts": "typescript",
        "tsx": "tsx",
        "json": "json",
        "yaml": "yaml",
        "yml": "yaml",
        "toml": "toml",
        "md": "markdown",
        "html": "html",
        "css": "css",
    }.get(suffix, suffix or "text")


def trim_code_snippet(text: str, *, max_lines: int = 24, max_chars: int = 2200) -> str:
    lines = text.splitlines()
    if len(lines) > max_lines:
        text = "\n".join(lines[:max_lines]) + "\n..."
    if len(text) > max_chars:
        text = text[: max_chars - 4].rstrip() + "\n..."
    return text


def fallback_config_answer(question: str, hits: list[SearchHit], terms: set[str]) -> str:
    for hit in hits[:4]:
        if hit.evidence_type != "config":
            continue
        for key, value in config_key_values(hit.text):
            key_folded = key.casefold()
            if is_manifest_like_hit(hit) and key_folded in {"source_path", "normalized_path", "attributes_path", "manifest_path"}:
                continue
            if key_folded in terms or any(term and term in key_folded for term in terms):
                return f"`{key}` = `{value}`（证据：{hit.source_path} {hit.span}）"
    return ""


def fallback_direct_answer(
    question: str,
    hits: list[SearchHit],
    *,
    path_mentioned: PathMentionPredicate,
    table_answer: TableAnswerExtractor,
) -> str:
    ordered_hits = [
        hit
        for _index, hit in sorted(
            enumerate(hits[:12]),
            key=lambda item: (0 if path_mentioned(item[1].source_path) else 1, item[0]),
        )
    ]
    for hit in ordered_hits:
        answer = table_answer(question, hit.text)
        if answer:
            return f"{answer}（证据：{hit.source_path} {hit.span}）"
    return ""


def fallback_comparison_answer(
    question: str,
    hits: list[SearchHit],
    *,
    asks_comparison_question: ComparisonPredicate,
) -> str:
    if not asks_comparison_question(question):
        return ""
    by_source: dict[str, SearchHit] = {}
    for hit in hits[:10]:
        if hit.source_path not in by_source:
            by_source[hit.source_path] = hit
        if len(by_source) >= 4:
            break
    if len(by_source) < 2:
        return ""
    lines = ["Comparison evidence:"]
    for source_path, hit in by_source.items():
        snippet = " ".join(hit.text.split())[:260]
        lines.append(f"- `{source_path}` {hit.span}: {snippet}")
    return "\n".join(lines)


def select_fallback_snippet(
    question: str,
    hits: list[SearchHit],
    providers: list[FallbackSnippetProvider],
) -> str:
    if not hits:
        return ""
    for provider in providers:
        snippet = provider(question, hits)
        if snippet:
            return snippet
    return ""


def compose_fallback_answer(
    question: str,
    hits: list[SearchHit],
    queries: list[str],
    *,
    hooks: FallbackAnswerHooks,
    analysis: dict[str, Any] | None = None,
    aggregation: dict[str, Any] | None = None,
    read_only_checks: dict[str, Any] | None = None,
    llm_error: str | None = None,
    web_results: list[dict[str, Any]] | None = None,
    display_question: str | None = None,
) -> str:
    reasoning_question = question
    answer_question = display_question or question
    if aggregation and analysis and analysis.get("intent") == "count":
        table_answer = hooks.direct_answer(reasoning_question, hits)
        if table_answer and hooks.looks_like_table_aggregate_question(reasoning_question):
            return compose_direct_table_fallback(
                answer_question,
                table_answer,
                hits,
                queries,
                read_only_checks=read_only_checks,
                llm_error=llm_error,
            )
        return compose_count_fallback(
            reasoning_question,
            hits,
            queries,
            analysis,
            aggregation,
            read_only_checks=read_only_checks,
            llm_error=llm_error,
        )
    if aggregation and aggregation.get("mode") == "line_range":
        return compose_line_range_fallback(answer_question, hits, aggregation, llm_error=llm_error)
    if aggregation and analysis and analysis.get("intent") == "list" and aggregation.get("mode") == "file_inventory":
        return compose_file_inventory_fallback(answer_question, hits, aggregation, llm_error=llm_error)
    if aggregation and analysis and analysis.get("intent") == "list" and aggregation.get("mode") == "symbol_inventory":
        return compose_symbol_inventory_fallback(answer_question, hits, aggregation, llm_error=llm_error)
    top_snippet = select_fallback_snippet(reasoning_question, hits, hooks.snippet_providers)
    return compose_generic_fallback_answer(
        answer_question,
        hits,
        queries,
        top_snippet=top_snippet,
        read_only_checks=read_only_checks,
        llm_error=llm_error,
        web_results=web_results,
    )


def extract_markdown_table_answer(question: str, text: str, *, keyword_terms: list[str]) -> str:
    query_terms = [
        term
        for term in keyword_terms
        if "." not in term
        and "/" not in term
        and term not in {"metric", "name", "item", "frequency", "value", "count"}
    ]
    if not query_terms:
        return ""
    question_folded = question.casefold()
    for headers, rows in markdown_tables(text):
        aggregate_answer = extract_markdown_table_aggregate_answer(question, headers, rows, keyword_terms=keyword_terms)
        if aggregate_answer:
            return aggregate_answer
        target_indexes = [
            index
            for index, header in enumerate(headers)
            if header and header.casefold() in question_folded and header.casefold() not in {"name", "item", "metric", "value"}
        ]
        row_terms = [term for term in query_terms if term.casefold() not in {header.casefold() for header in headers}]
        best_row: tuple[int, list[str]] | None = None
        for row in rows:
            row_text = " ".join(row).casefold()
            score = sum(1 for term in row_terms if term.casefold() in row_text)
            if score > 0 and (best_row is None or score > best_row[0]):
                best_row = (score, row)
        if best_row and target_indexes:
            row = best_row[1]
            for index in target_indexes:
                if index < len(row) and row[index]:
                    return f"{headers[index]} = {row[index]}"
    best: tuple[int, list[str]] | None = None
    for row in markdown_table_rows(text):
        row_text = " ".join(row).casefold()
        score = sum(1 for term in query_terms if term.casefold() in row_text)
        if score > 0 and (best is None or score > best[0]):
            best = (score, row)
    if best is None:
        return ""
    row = [cell for cell in best[1] if cell]
    if len(row) < 2:
        return ""
    return f"{row[0]} = {row[-1]}"


def looks_like_table_aggregate_question(question: str) -> bool:
    return table_aggregate_mode(question) != ""


def table_aggregate_mode(question: str) -> str:
    lowered = question.casefold()
    if any(marker in lowered for marker in ("highest", "largest", "maximum", "max", "最多", "最大", "最高")):
        return "max"
    if any(marker in lowered for marker in ("lowest", "smallest", "minimum", "min", "最少", "最小", "最低")):
        return "min"
    if any(marker in lowered for marker in ("average", "mean", "avg", "平均", "均值")):
        return "average"
    if any(marker in lowered for marker in ("sum", "total", "combined", "总和", "合计", "总计", "加起来")):
        return "sum"
    if any(marker in lowered for marker in ("how many", "count", "多少", "几个", "几条")):
        return "row_count"
    return ""


def extract_markdown_table_aggregate_answer(
    question: str,
    headers: list[str],
    rows: list[list[str]],
    *,
    keyword_terms: list[str],
) -> str:
    mode = table_aggregate_mode(question)
    if not mode:
        return ""
    if mode == "row_count":
        return extract_markdown_table_row_count_answer(question, headers, rows, keyword_terms=keyword_terms)
    question_folded = question.casefold()
    target_indexes = [
        index
        for index, header in enumerate(headers)
        if header and header.casefold() in question_folded and column_has_numeric_values(rows, index)
    ]
    if not target_indexes:
        target_indexes = [
            index
            for index, _header in enumerate(headers)
            if column_has_numeric_values(rows, index)
        ][:1]
        if not target_indexes:
            return ""
    row_terms = table_row_filter_terms(question, headers, keyword_terms=keyword_terms)
    for index in target_indexes:
        values: list[tuple[float, list[str]]] = []
        for row in rows:
            row_text = " ".join(row).casefold()
            if row_terms and not all(term.casefold() in row_text for term in row_terms):
                continue
            if index < len(row):
                number = parse_table_number(row[index])
                if number is not None:
                    values.append((number, row))
        if not values:
            continue
        if mode == "sum":
            total = sum(value for value, _row in values)
            return f"{headers[index]} total = {format_table_number(total)}"
        if mode == "average":
            average = sum(value for value, _row in values) / len(values)
            return f"{headers[index]} average = {format_table_number(average)}"
        selected_value, selected_row = (max if mode == "max" else min)(values, key=lambda item: item[0])
        label = "highest" if mode == "max" else "lowest"
        label_parts = table_row_label_parts(question, headers, selected_row, numeric_index=index)
        prefix = "; ".join(label_parts)
        value_part = f"{headers[index]} = {format_table_number(selected_value)}"
        return f"{prefix}; {value_part}" if prefix else f"{headers[index]} {label} = {format_table_number(selected_value)}"
    return ""


def extract_markdown_table_row_count_answer(
    question: str,
    headers: list[str],
    rows: list[list[str]],
    *,
    keyword_terms: list[str],
) -> str:
    row_terms = table_row_filter_terms(question, headers, keyword_terms=keyword_terms)
    matched_rows = []
    for row in rows:
        row_text = " ".join(row).casefold()
        if row_terms and not all(term.casefold() in row_text for term in row_terms):
            continue
        matched_rows.append(row)
    if row_terms and not matched_rows:
        return ""
    label = "matching rows" if row_terms else "rows"
    return f"{label} = {len(matched_rows)}"


def table_row_filter_terms(question: str, headers: list[str], *, keyword_terms: list[str]) -> list[str]:
    header_terms = {header.casefold() for header in headers}
    ignored = {
        "count",
        "how",
        "many",
        "row",
        "rows",
        "record",
        "records",
        "entry",
        "entries",
        "sum",
        "total",
        "combined",
        "highest",
        "largest",
        "maximum",
        "max",
        "lowest",
        "smallest",
        "minimum",
        "min",
        "average",
        "mean",
        "avg",
        "column",
        "table",
        "list",
        "has",
        "have",
        "had",
        "does",
        "with",
        "where",
        "which",
        "what",
        "this",
        "that",
        "these",
        "those",
    }
    terms: list[str] = []
    for term in keyword_terms:
        folded = term.casefold()
        if "." in folded or "/" in folded or folded in ignored:
            continue
        if matches_table_header_term(folded, header_terms):
            continue
        terms.append(term)
    return _dedupe_texts(terms, limit=6)


def matches_table_header_term(term: str, header_terms: set[str]) -> bool:
    if term in header_terms:
        return True
    candidates = {term}
    if term.endswith("ies") and len(term) > 3:
        candidates.add(term[:-3] + "y")
    if term.endswith("es") and len(term) > 2:
        candidates.add(term[:-2])
    if term.endswith("s") and len(term) > 1:
        candidates.add(term[:-1])
    return bool(candidates.intersection(header_terms))


def table_row_label_parts(question: str, headers: list[str], row: list[str], *, numeric_index: int) -> list[str]:
    question_folded = question.casefold()
    explicit_indexes = [
        index
        for index, header in enumerate(headers)
        if index != numeric_index and header and header.casefold() in question_folded
    ]
    if not explicit_indexes:
        explicit_indexes = [
            index
            for index, _header in enumerate(headers)
            if index != numeric_index and index < len(row) and parse_table_number(row[index]) is None
        ][:1]
    parts: list[str] = []
    for index in explicit_indexes:
        if index < len(row) and row[index]:
            parts.append(f"{headers[index]} = {row[index]}")
    return parts


def column_has_numeric_values(rows: list[list[str]], index: int) -> bool:
    return any(index < len(row) and parse_table_number(row[index]) is not None for row in rows)


def parse_table_number(value: str) -> float | None:
    text = str(value or "").strip().replace(",", "")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def format_table_number(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = text.splitlines()
    index = 0
    while index + 1 < len(lines):
        header_line = lines[index].strip()
        separator_line = lines[index + 1].strip()
        if not (
            header_line.startswith("|")
            and header_line.endswith("|")
            and separator_line.startswith("|")
            and re.fullmatch(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?", separator_line)
        ):
            index += 1
            continue
        headers = [cell.strip() for cell in header_line.strip("|").split("|")]
        rows: list[list[str]] = []
        index += 2
        while index < len(lines):
            line = lines[index].strip()
            if not (line.startswith("|") and line.endswith("|")):
                break
            row = [cell.strip() for cell in line.strip("|").split("|")]
            if row and any(cell for cell in row):
                rows.append(row)
            index += 1
        if headers and rows:
            tables.append((headers, rows))
    return tables


def markdown_table_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if not cells or all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
            continue
        next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if next_line.startswith("|") and re.fullmatch(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?", next_line):
            continue
        rows.append(cells)
    return rows


def compose_count_fallback(
    question: str,
    hits: list[SearchHit],
    queries: list[str],
    analysis: dict[str, Any],
    aggregation: dict[str, Any],
    *,
    read_only_checks: dict[str, Any] | None = None,
    llm_error: str | None = None,
) -> str:
    count = int(aggregation.get("count") or 0)
    subject = str(aggregation.get("subject") or analysis.get("subject") or "相关对象")
    unit = str(aggregation.get("unit") or analysis.get("unit") or "")
    unit_text = unit if unit and len(unit) <= 3 else "个"
    method = str(aggregation.get("method") or "按 `source_path` 去重计数")
    lines = [
        f"我按多轮工具调用检索了这个问题：{question}",
        "",
        f"结论：当前索引里能确认 {count} {unit_text}{subject}相关证据。",
        "",
        f"检索轮次：{len(queries)}；聚合方式：{method}；命中证据：{len(hits)} 条。",
        "",
    ]
    items = aggregation.get("items") or []
    if items:
        lines.append("计数明细：")
        for index, item in enumerate(items[:12], start=1):
            label = item.get("label") or f"#{index}"
            source_path = item.get("source_path") or ""
            line = item.get("line") or ""
            text = str(item.get("text") or "").strip()
            location = f"`{source_path}`"
            if line:
                location += f" L{line}"
            lines.append(f"{index}. {label} - {location}：{text[:180]}")
        lines.append("")
    if llm_error:
        lines.extend([f"回答 LLM 当前不可用或调用失败：{llm_error[:300]}", ""])
    if hits:
        lines.append("可引用证据：")
        for index, hit in enumerate(hits[:8], start=1):
            snippet = " ".join(hit.text.split())[:260]
            lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    else:
        lines.append("我没有找到足够证据，不能把推断当作事实。请确认文件已上传、同步并完成索引。")
    if read_only_checks and read_only_checks.get("commands"):
        commands = read_only_checks.get("commands") or []
        successful = sum(1 for item in commands if item.get("exit_code") == 0)
        lines.extend(["", f"只读验证：执行 {len(commands)} 个安全只读检查，{successful} 个返回命中或目录结果。"])
    return "\n".join(lines)


def compose_direct_table_fallback(
    question: str,
    table_answer: str,
    hits: list[SearchHit],
    queries: list[str],
    *,
    read_only_checks: dict[str, Any] | None = None,
    llm_error: str | None = None,
) -> str:
    lines = [
        f"我按多轮工具调用检索了这个问题：{question}",
        "",
        str(table_answer),
        "",
        f"检索轮次：{len(queries)}；命中证据：{len(hits)} 条。",
        "",
        "可引用证据：",
    ]
    for index, hit in enumerate(hits[:6], start=1):
        snippet = " ".join(hit.text.split())[:360]
        lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    if llm_error:
        lines.extend(["", f"LLM 错误：{llm_error[:300]}"])
    if read_only_checks and read_only_checks.get("commands"):
        commands = read_only_checks.get("commands") or []
        successful = sum(1 for item in commands if item.get("exit_code") == 0)
        lines.extend(["", f"只读验证：执行 {len(commands)} 个安全只读检查，{successful} 个返回命中或目录结果。"])
    return "\n".join(lines)


def compose_generic_fallback_answer(
    question: str,
    hits: list[SearchHit],
    queries: list[str],
    *,
    top_snippet: str = "",
    read_only_checks: dict[str, Any] | None = None,
    llm_error: str | None = None,
    web_results: list[dict[str, Any]] | None = None,
) -> str:
    lines = [
        f"我按多轮工具调用检索了这个问题：{question}",
        "",
        f"检索轮次：{len(queries)}；命中证据：{len(hits)} 条。",
        "",
        "回答 LLM 当前不可用，所以我先给出可引用的证据摘要："
        if llm_error
        else "当前未启用回答 LLM，所以我先给出可引用的证据摘要：",
        "",
    ]
    if llm_error:
        lines.extend([f"LLM 错误：{llm_error[:300]}", ""])
    if hits:
        snippet = top_snippet or " ".join(hits[0].text.split())[:420]
        lines.extend(
            [
                f"根据最相关证据，{snippet}",
                "",
                "可引用证据：",
            ]
        )
    for index, hit in enumerate(hits[:6], start=1):
        snippet = " ".join(hit.text.split())[:360]
        lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    if not hits:
        lines.append("我没有找到足够证据，不能把推断当作事实。请确认文件已上传、同步并完成索引。")
    if web_results:
        lines.extend(["", "WebSearch 补充资料（未写入本地镜像库）："])
        for index, item in enumerate(web_results[:3], start=1):
            lines.append(f"{index}. {item.get('title')} - {item.get('url')}")
    if read_only_checks and read_only_checks.get("commands"):
        commands = read_only_checks.get("commands") or []
        successful = sum(1 for item in commands if item.get("exit_code") == 0)
        lines.extend(["", f"只读验证：执行 {len(commands)} 个安全只读检查，{successful} 个返回命中或目录结果。"])
    lines.append("")
    lines.append("启用 LLM 后，最后一轮 `compose_answer` 会把这些证据组织成自然语言答案。")
    return "\n".join(lines)


def compose_line_range_fallback(
    question: str,
    hits: list[SearchHit],
    aggregation: dict[str, Any],
    *,
    llm_error: str | None = None,
) -> str:
    ranges = aggregation.get("ranges") or []
    source_path = aggregation.get("source_path") or aggregation.get("requested_path") or ""
    lines = [f"我按行号读取了这个问题：{question}", ""]
    if llm_error:
        lines.extend([f"LLM 错误：{llm_error[:300]}", ""])
    if not ranges:
        lines.append(f"没有找到 `{source_path}` 的指定行段。")
        return "\n".join(lines)
    for item in ranges[:6]:
        language = code_fence_language(str(item.get("source_path") or source_path))
        lines.extend(
            [
                f"`{item.get('source_path')}` {item.get('span')} [{item.get('evidence_type')}]：",
                f"```{language}",
                str(item.get("text") or ""),
                "```",
                "",
            ]
        )
    if hits:
        lines.append("可引用证据：")
        for index, hit in enumerate(hits[:6], start=1):
            lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]")
    return "\n".join(lines).rstrip()


def compose_file_inventory_fallback(
    question: str,
    hits: list[SearchHit],
    aggregation: dict[str, Any],
    *,
    llm_error: str | None = None,
) -> str:
    files = aggregation.get("files") or []
    lines = [
        f"我按文件清单工具检索了这个问题：{question}",
        "",
        f"匹配范围：`{aggregation.get('filter') or 'all_files'}`；共找到 {aggregation.get('count', len(files))} 个文件。",
        "",
    ]
    if llm_error:
        lines.extend([f"LLM 错误：{llm_error[:300]}", ""])
    if files:
        lines.append("文件清单：")
        for index, item in enumerate(files[:20], start=1):
            lines.append(f"{index}. `{item.get('source_path')}` {item.get('span') or ''} [{item.get('evidence_type') or ''}]")
    else:
        lines.append("没有找到匹配的文件。")
    if hits:
        lines.extend(["", "可引用证据："])
        allowed_sources = {str(item.get("source_path") or "") for item in files if isinstance(item, dict)}
        relevant_hits = [hit for hit in hits if not allowed_sources or hit.source_path in allowed_sources]
        for index, hit in enumerate(relevant_hits[:6], start=1):
            snippet = " ".join(hit.text.split())[:240]
            lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    return "\n".join(lines)


def compose_symbol_inventory_fallback(
    question: str,
    hits: list[SearchHit],
    aggregation: dict[str, Any],
    *,
    llm_error: str | None = None,
) -> str:
    symbols = aggregation.get("symbols") or []
    lines = [
        f"我按符号清单工具检索了这个问题：{question}",
        "",
        f"匹配范围：`{aggregation.get('filter') or 'all_symbols'}`；共找到 {aggregation.get('count', len(symbols))} 个符号。",
        "",
    ]
    if llm_error:
        lines.extend([f"LLM 错误：{llm_error[:300]}", ""])
    if symbols:
        lines.append("符号清单：")
        for index, item in enumerate(symbols[:30], start=1):
            line = int(item.get("line") or 0)
            location = f"L{line}" if line > 0 else "L?"
            lines.append(f"{index}. `{item.get('symbol')}` ({item.get('kind')}) - `{item.get('source_path')}` {location}")
    else:
        lines.append("没有找到匹配的符号。")
    if hits:
        lines.extend(["", "可引用证据："])
        allowed_sources = {str(item.get("source_path") or "") for item in symbols if isinstance(item, dict)}
        relevant_hits = [hit for hit in hits if not allowed_sources or hit.source_path in allowed_sources]
        for index, hit in enumerate(relevant_hits[:6], start=1):
            snippet = " ".join(hit.text.split())[:240]
            lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    return "\n".join(lines)


def fallback_reference_location(question: str, hits: list[SearchHit], *, english_stopwords: set[str] | frozenset[str]) -> str:
    if not asks_reference_location(question):
        return ""
    references: list[str] = []
    for hit in hits[:8]:
        for line_number, line in reference_lines(question, hit, english_stopwords=english_stopwords):
            references.append(f"`{hit.source_path}` L{line_number}: `{line.strip()}`")
            if len(references) >= 4:
                break
        if len(references) >= 4:
            break
    if not references:
        return ""
    return "调用/引用位置：\n" + "\n".join(f"- {item}" for item in references)


def fallback_symbol_location(
    question: str,
    project_map: dict[str, Any],
    hits: list[SearchHit],
    *,
    keyword_terms: list[str],
) -> str:
    if not asks_definition_location(question):
        return ""
    terms = {term.casefold() for term in keyword_terms}
    hit_sources = {hit.source_path for hit in hits[:8]}
    for item in project_map.get("relevant_symbols", []):
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol") or "")
        source_path = str(item.get("source_path") or "")
        line = int(item.get("line") or 0)
        if not symbol or not source_path or line <= 0:
            continue
        if symbol.casefold() not in terms and not any(term and term in symbol.casefold() for term in terms):
            continue
        if hit_sources and source_path not in hit_sources:
            continue
        return f"`{symbol}` 定义在 `{source_path}` L{line}（证据：symbol index + cited chunk）"
    return ""


def fallback_hit_location(question: str, hits: list[SearchHit]) -> str:
    if not asks_location(question):
        return ""
    for hit in hits[:8]:
        if is_manifest_like_hit(hit):
            continue
        return f"最相关证据在 `{hit.source_path}` {hit.span} [{hit.evidence_type}]"
    return ""


def asks_definition_location(question: str) -> bool:
    lowered = question.casefold()
    if asks_reference_location(question):
        return False
    return any(marker in lowered for marker in ("defined", "definition", "定义", "在哪里定义", "在哪定义"))


def asks_reference_location(question: str) -> bool:
    lowered = question.casefold()
    return any(
        marker in lowered
        for marker in (
            "called",
            "call site",
            "callsite",
            "referenced",
            "reference",
            "references",
            "used",
            "usage",
            "调用",
            "被调",
            "引用",
            "使用",
            "用到",
        )
    )


def asks_location(question: str) -> bool:
    lowered = question.casefold()
    if re.search(r"\b(file|line|path|location)\b", lowered):
        return True
    return any(
        marker in lowered
        for marker in (
            "where",
            "defined",
            "definition",
            "exactly",
            "在哪",
            "哪里",
            "定义",
            "第几行",
            "位置",
            "路径",
            "哪个文件",
            "文件",
            "行号",
        )
    )


def hit_has_reference_line(question: str, hit: SearchHit, *, english_stopwords: set[str] | frozenset[str]) -> bool:
    return bool(reference_lines(question, hit, english_stopwords=english_stopwords))


def reference_lines(
    question: str,
    hit: SearchHit,
    *,
    english_stopwords: set[str] | frozenset[str],
) -> list[tuple[int, str]]:
    names = reference_terms(question, english_stopwords=english_stopwords)
    if not names:
        return []
    start_line = span_start_line(hit.span) or 1
    wants_call = any(marker in question.casefold() for marker in ("called", "call site", "callsite", "调用", "被调"))
    matches: list[tuple[int, str]] = []
    for offset, line in enumerate(hit.text.splitlines()):
        folded = line.casefold()
        if not any(re.search(rf"\b{re.escape(name.casefold())}\b", folded) for name in names):
            continue
        if is_definition_line(line, names):
            continue
        if wants_call and is_import_only_line(line):
            continue
        if wants_call and not any(f"{name}(" in line for name in names):
            continue
        matches.append((start_line + offset, line))
    return matches


def reference_terms(question: str, *, english_stopwords: set[str] | frozenset[str]) -> list[str]:
    terms = []
    ignored = {
        "called",
        "call",
        "site",
        "referenced",
        "reference",
        "references",
        "used",
        "usage",
        "where",
        "exactly",
    }
    for term in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", question):
        lowered = term.casefold()
        if lowered in english_stopwords or lowered in ignored:
            continue
        terms.append(term)
    return _dedupe_texts(terms, limit=6)


def is_definition_line(line: str, names: list[str]) -> bool:
    stripped = line.strip()
    return any(
        re.match(rf"(async\s+def|def|class|function|const|let|var)\s+{re.escape(name)}\b", stripped)
        for name in names
    )


def is_import_only_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith(("import ", "from ")) and "(" not in stripped


def is_manifest_like_hit(hit: SearchHit) -> bool:
    source = hit.source_path.replace("\\", "/").casefold()
    normalized = hit.normalized_path.replace("\\", "/").casefold()
    return (
        source.endswith(".manifest.json")
        or normalized.endswith(".manifest.json")
        or "/attributes/" in normalized
        or source.endswith(".attributes.json")
    )


def config_key_values(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    stripped_text = text.strip()
    pairs.extend(_flatten_config_values(_parse_config_value_object(stripped_text)))
    for line in text.splitlines():
        stripped = line.strip().strip(",")
        pairs.extend(_flatten_config_values(_parse_config_value_object(stripped)))
        match = re.match(r'^"?([A-Za-z0-9_.-]+)"?\s*[:=]\s*"?([^"#,]+?)"?\s*$', stripped)
        if match:
            pairs.append((match.group(1), match.group(2).strip()))
    deduped: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for key, value in pairs:
        marker = (key, value)
        if marker not in seen:
            seen.add(marker)
            deduped.append(marker)
    return deduped


def _parse_config_value_object(text: str) -> Any:
    if not text:
        return None
    parsers = []
    if text.startswith("{") and text.endswith("}"):
        parsers.append(lambda value: json.loads(value))
    if re.search(r"^\s*\[[A-Za-z0-9_.-]+\]\s*$", text, re.MULTILINE):
        parsers.append(lambda value: tomllib.loads(value))
    if re.search(r"^\s*[A-Za-z0-9_.-]+\s*:", text, re.MULTILINE):
        def parse_yaml(value: str) -> Any:
            import yaml

            return yaml.safe_load(value)

        parsers.append(parse_yaml)
    if re.search(r"^\s*\[[A-Za-z0-9_.-]+\]\s*$", text, re.MULTILINE):
        def parse_ini(value: str) -> Any:
            parser = configparser.ConfigParser()
            parser.read_string(value)
            return {section: dict(parser.items(section)) for section in parser.sections()}

        parsers.append(parse_ini)
    for parser in parsers:
        try:
            data = parser(text)
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    return None


def _flatten_config_values(value: Any, prefix: str = "") -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            path = f"{prefix}.{key_text}" if prefix else key_text
            if isinstance(child, (dict, list)):
                pairs.extend(_flatten_config_values(child, path))
            else:
                pairs.append((path, "" if child is None else str(child)))
    elif isinstance(value, list):
        for index, child in enumerate(value[:20]):
            path = f"{prefix}[{index}]" if prefix else f"[{index}]"
            if isinstance(child, (dict, list)):
                pairs.extend(_flatten_config_values(child, path))
            else:
                pairs.append((path, "" if child is None else str(child)))
    return pairs


def _dedupe_texts(values: list[str], *, limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).split()).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]


__all__ = [
    "DirectAnswerProvider",
    "FallbackAnswerHooks",
    "asks_definition_location",
    "asks_code_snippet",
    "asks_location",
    "asks_reference_location",
    "code_fence_language",
    "column_has_numeric_values",
    "compose_count_fallback",
    "compose_direct_table_fallback",
    "compose_file_inventory_fallback",
    "compose_fallback_answer",
    "compose_generic_fallback_answer",
    "compose_line_range_fallback",
    "compose_symbol_inventory_fallback",
    "config_key_values",
    "extract_markdown_table_aggregate_answer",
    "extract_markdown_table_answer",
    "extract_markdown_table_row_count_answer",
    "fallback_code_snippet",
    "fallback_comparison_answer",
    "fallback_config_answer",
    "fallback_direct_answer",
    "fallback_hit_location",
    "fallback_reference_location",
    "fallback_symbol_location",
    "FallbackSnippetProvider",
    "format_table_number",
    "hit_has_reference_line",
    "is_definition_line",
    "is_import_only_line",
    "is_manifest_like_hit",
    "looks_like_table_aggregate_question",
    "markdown_table_rows",
    "markdown_tables",
    "matches_table_header_term",
    "parse_table_number",
    "reference_lines",
    "reference_terms",
    "select_fallback_snippet",
    "TableAggregatePredicate",
    "span_start_line",
    "table_aggregate_mode",
    "table_row_filter_terms",
    "table_row_label_parts",
    "trim_code_snippet",
]
