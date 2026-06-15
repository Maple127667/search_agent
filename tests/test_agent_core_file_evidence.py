from search_agent.agent_core.file_evidence import best_markdown_page_span, file_evidence_windows, select_file_evidence_text


def test_select_file_evidence_returns_full_small_file() -> None:
    text = "# Note\n\nsmall content\n"

    evidence, meta = select_file_evidence_text(text, ["small"], direct_char_limit=200)

    assert evidence == text
    assert meta["strategy"] == "full_mirror"
    assert meta["truncated"] is False
    assert meta["selected_segments"] == []


def test_select_file_evidence_finds_late_focused_segment() -> None:
    late_marker = "LateNeedle: standard color is #7BA7FF"
    filler = "\n".join(f"filler line {index}" for index in range(900))
    text = f"# Large\n\n{filler}\n\n{late_marker}\n"

    evidence, meta = select_file_evidence_text(
        text,
        ["LateNeedle", "standard color"],
        direct_char_limit=120,
        focused_char_budget=5000,
        segment_chars=700,
    )

    assert meta["strategy"] == "focused_excerpt"
    assert meta["truncated"] is True
    assert late_marker in evidence
    assert "not a head-only truncation" in evidence
    assert meta["selected_segments"]


def test_select_file_evidence_summary_samples_across_file() -> None:
    head_marker = "HeadSummaryMarker"
    tail_marker = "TailSummaryMarker"
    body = "\n".join(f"middle line {index}" for index in range(120))
    text = f"{head_marker}\n{body}\n{tail_marker}\n"

    evidence, meta = select_file_evidence_text(
        text,
        [],
        summary_like=True,
        direct_char_limit=80,
        focused_char_budget=7000,
        segment_chars=320,
    )

    assert meta["strategy"] == "focused_excerpt"
    assert head_marker in evidence
    assert tail_marker in evidence
    assert len(meta["selected_segments"]) >= 2


def test_file_evidence_windows_splits_oversized_line() -> None:
    text = "x" * 25

    windows = file_evidence_windows(text, segment_chars=10)

    assert [len(window["text"]) for window in windows] == [10, 10, 5]
    assert all(window["start_line"] == 1 for window in windows)


def test_best_markdown_page_span_uses_focused_page_section() -> None:
    text = "# spec.pdf\n\n## Page 1\n\nOverview only.\n\n## Page 2\n\nPDF page two torque limit is 12 Nm.\n"

    assert best_markdown_page_span(text, ["torque", "limit", "page two"]) == "P2"
