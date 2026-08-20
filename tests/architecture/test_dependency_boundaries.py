"""Executable guardrails for the documented package boundaries."""

from __future__ import annotations

import ast
from pathlib import Path

SOURCE_ROOT = Path("src/search_agent")
MAX_PYTHON_LINES = 500
MAX_REVIEW_LINES = 150
REVIEWED_STATIC_FILES = {
    "src/search_agent/interfaces/http/static/components.css",
    "src/search_agent/interfaces/http/static/index.html",
    "src/search_agent/interfaces/http/static/shell.css",
}
ALLOWED_PREFIXES = {
    "domain": ("search_agent.domain",),
    "ports": ("search_agent.domain", "search_agent.ports"),
    "application": (
        "search_agent.application",
        "search_agent.domain",
        "search_agent.ports",
    ),
    "adapters": (
        "search_agent.adapters",
        "search_agent.domain",
        "search_agent.ports",
    ),
}
KNOWN_EXCEPTIONS: set[tuple[str, str]] = set()
BOOTSTRAP_ENTRYPOINTS = {"src/search_agent/interfaces/cli/main.py"}
AGGREGATE_CATALOG_PORTS = {"CatalogPort", "SourceCatalogPort"}


def test_core_packages_only_import_allowed_layers() -> None:
    violations: list[str] = []
    for layer, allowed in ALLOWED_PREFIXES.items():
        for path in (SOURCE_ROOT / layer).rglob("*.py"):
            for imported in _absolute_imports(path):
                if imported.startswith("search_agent") and not imported.startswith(allowed):
                    violations.append(f"{path.as_posix()}: {imported}")
    assert violations == []


def test_interface_adapter_dependency_does_not_expand_beyond_registered_debt() -> None:
    actual = {
        (path.as_posix(), imported)
        for path in (SOURCE_ROOT / "interfaces").rglob("*.py")
        for imported in _absolute_imports(path)
        if imported.startswith("search_agent.adapters")
    }
    assert actual == KNOWN_EXCEPTIONS


def test_only_process_entrypoint_imports_bootstrap_from_interfaces() -> None:
    actual = {
        path.as_posix()
        for path in (SOURCE_ROOT / "interfaces").rglob("*.py")
        if any(
            imported.startswith("search_agent.bootstrap")
            for imported in _absolute_imports(path)
        )
    }
    assert actual == BOOTSTRAP_ENTRYPOINTS


def test_application_services_do_not_depend_on_aggregate_catalog_ports() -> None:
    violations: list[str] = []
    for path in (SOURCE_ROOT / "application").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module not in {
                "search_agent.ports",
                "search_agent.ports.storage",
            }:
                continue
            broad = sorted(
                alias.name for alias in node.names if alias.name in AGGREGATE_CATALOG_PORTS
            )
            if broad:
                violations.append(f"{path.as_posix()}: {', '.join(broad)}")
    assert violations == []


def test_production_python_modules_remain_bounded() -> None:
    oversized = {
        path.as_posix(): len(path.read_text(encoding="utf-8").splitlines())
        for path in SOURCE_ROOT.rglob("*.py")
        if len(path.read_text(encoding="utf-8").splitlines()) > MAX_PYTHON_LINES
    }
    assert oversized == {}


def test_large_static_files_have_an_explicit_review_record() -> None:
    static_root = SOURCE_ROOT / "interfaces" / "http" / "static"
    actual = {
        path.as_posix()
        for path in static_root.iterdir()
        if path.suffix in {".css", ".html", ".js"}
        and len(path.read_text(encoding="utf-8").splitlines()) > MAX_REVIEW_LINES
    }
    assert actual == REVIEWED_STATIC_FILES


def _absolute_imports(path: Path) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imports.append(node.module)
    return tuple(imports)
