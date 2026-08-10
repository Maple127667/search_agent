"""Executable guardrails for the documented package boundaries."""

from __future__ import annotations

import ast
from pathlib import Path

SOURCE_ROOT = Path("src/search_agent")
MAX_PYTHON_LINES = 500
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
KNOWN_EXCEPTIONS = {
    (
        "src/search_agent/interfaces/http/controller.py",
        "search_agent.adapters.models",
    ),
}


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


def test_production_python_modules_remain_bounded() -> None:
    oversized = {
        path.as_posix(): len(path.read_text(encoding="utf-8").splitlines())
        for path in SOURCE_ROOT.rglob("*.py")
        if len(path.read_text(encoding="utf-8").splitlines()) > MAX_PYTHON_LINES
    }
    assert oversized == {}


def _absolute_imports(path: Path) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imports.append(node.module)
    return tuple(imports)
