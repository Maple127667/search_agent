"""Keep the documentation entrypoint complete and local links valid."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
REQUIRED_DOCUMENTS = {
    Path("docs/README.md"),
    Path("docs/architecture/system.md"),
    Path("docs/architecture/modules.md"),
    Path("docs/architecture/data-pipeline.md"),
    Path("docs/architecture/query-pipeline.md"),
    Path("docs/architecture/decisions.md"),
    Path("docs/engineering/quality.md"),
    Path("docs/engineering/change-playbook.md"),
    Path("docs/operations.md"),
    Path("docs/roadmap.md"),
}


def test_canonical_document_set_exists_without_superseded_monoliths() -> None:
    assert all(path.is_file() for path in REQUIRED_DOCUMENTS)
    assert not Path("docs/testing.md").exists()
    assert not Path("docs/architecture/v4-architecture.md").exists()


def test_all_local_markdown_links_resolve() -> None:
    broken: list[str] = []
    markdown_files = (Path("README.md"), Path("AGENTS.md"), *Path("docs").rglob("*.md"))
    for source in markdown_files:
        text = source.read_text(encoding="utf-8")
        for raw_target in MARKDOWN_LINK.findall(text):
            target = raw_target.strip().strip("<>").split("#", 1)[0]
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            destination = (source.parent / unquote(target)).resolve()
            if not destination.exists():
                broken.append(f"{source.as_posix()} -> {raw_target}")
    assert broken == []


def test_documented_runtime_limits_match_executable_defaults() -> None:
    operations = Path("docs/operations.md").read_text(encoding="utf-8")
    data_pipeline = Path("docs/architecture/data-pipeline.md").read_text(encoding="utf-8")
    assert "32000000" in operations
    assert "20 MB" in operations
    assert "25,000,000 bytes" in data_pipeline
    assert "50,000,000 bytes" in data_pipeline
