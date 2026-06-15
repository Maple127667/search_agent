from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import shutil
import subprocess


SecretPredicate = Callable[[str], bool]


TEXT_SEARCH_GLOBS = [
    "*.py",
    "*.js",
    "*.ts",
    "*.tsx",
    "*.md",
    "*.json",
    "*.txt",
    "*.yaml",
    "*.yml",
    "*.toml",
    "*.csv",
    "*.tsv",
]


def run_read_only_validation(
    normalized_root: Path,
    terms: list[str],
    *,
    should_run: bool,
    source_root: Path | None = None,
    index_filename: str,
    secret_predicate: SecretPredicate,
    rg_path: str | None = None,
) -> dict[str, Any]:
    if not should_run:
        return {"commands": [], "policy": "skipped: no read-only validation needed"}

    commands: list[dict[str, Any]] = []
    rg_executable = shutil.which("rg") if rg_path is None else rg_path
    roots = validation_roots(normalized_root, source_root)
    for kind, validation_root in roots:
        if rg_executable:
            commands.append(run_read_only_command(validation_root, [rg_executable, "--files"], label="rg --files", root_kind=kind))
            for term in validation_terms(terms, secret_predicate=secret_predicate)[:3]:
                commands.append(
                    run_read_only_command(
                        validation_root,
                        [
                            rg_executable,
                            "-n",
                            "--hidden",
                            *[item for glob in TEXT_SEARCH_GLOBS for item in ("--glob", glob)],
                            "-i",
                            "-e",
                            term,
                            ".",
                        ],
                        label=f"rg -n -e {term}",
                        root_kind=kind,
                    )
                )
        else:
            commands.append(python_file_inventory(validation_root, root_kind=kind, index_filename=index_filename))
            for term in validation_terms(terms, secret_predicate=secret_predicate)[:3]:
                commands.append(
                    python_text_search(
                        validation_root,
                        term,
                        root_kind=kind,
                        index_filename=index_filename,
                    )
                )
    return {
        "commands": commands,
        "roots": [{"kind": kind, "path": str(path)} for kind, path in roots],
        "policy": "Only fixed whitelisted read-only inventory/search commands are allowed across source and normalized roots; no shell interpolation and no writes.",
    }


def validation_roots(normalized_root: Path, source_root: Path | None) -> list[tuple[str, Path]]:
    roots: list[tuple[str, Path]] = []
    if source_root is not None and source_root.exists():
        roots.append(("source", source_root))
    roots.append(("normalized", normalized_root))
    deduped: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for kind, root in roots:
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            deduped.append((kind, resolved))
    return deduped


def validation_terms(terms: list[str], *, secret_predicate: SecretPredicate) -> list[str]:
    result: list[str] = []
    for term in terms:
        clean = str(term).strip()
        if len(clean) < 2:
            continue
        if secret_predicate(clean):
            continue
        if clean not in result:
            result.append(clean)
    return result or ["."]


def run_read_only_command(root: Path, command: list[str], *, label: str, root_kind: str) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            check=False,
        )
        stdout_lines = completed.stdout.splitlines()
        stderr_lines = completed.stderr.splitlines()
        return {
            "root_kind": root_kind,
            "label": label,
            "command": display_command(command),
            "exit_code": completed.returncode,
            "stdout_preview": stdout_lines[:60],
            "stdout_line_count": len(stdout_lines),
            "stderr_preview": stderr_lines[:20],
            "truncated": len(stdout_lines) > 60 or len(stderr_lines) > 20,
        }
    except Exception as exc:
        return {
            "root_kind": root_kind,
            "label": label,
            "command": display_command(command),
            "exit_code": None,
            "stdout_preview": [],
            "stdout_line_count": 0,
            "stderr_preview": [str(exc)[:300]],
            "truncated": False,
        }


def display_command(command: list[str]) -> list[str]:
    return [Path(command[0]).name, *command[1:]]


def python_file_inventory(root: Path, *, root_kind: str, index_filename: str) -> dict[str, Any]:
    files = [
        path.relative_to(root).as_posix()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not is_private_runtime_file(path, index_filename=index_filename)
    ]
    return {
        "root_kind": root_kind,
        "label": "python file inventory fallback",
        "command": ["python", "list files"],
        "exit_code": 0,
        "stdout_preview": files[:60],
        "stdout_line_count": len(files),
        "stderr_preview": [],
        "truncated": len(files) > 60,
    }


def python_text_search(root: Path, term: str, *, root_kind: str, index_filename: str) -> dict[str, Any]:
    matches: list[str] = []
    for path in sorted(root.rglob("*")):
        if (
            not path.is_file()
            or is_private_runtime_file(path, index_filename=index_filename)
            or path.suffix.lower() not in {".md", ".json", ".txt"}
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        folded_term = term.casefold()
        for line_number, line in enumerate(text.splitlines(), start=1):
            if folded_term in line.casefold():
                matches.append(f"{path.relative_to(root).as_posix()}:{line_number}:{line[:240]}")
                if len(matches) >= 60:
                    break
        if len(matches) >= 60:
            break
    return {
        "root_kind": root_kind,
        "label": f"python text search {term}",
        "command": ["python", "search", term],
        "exit_code": 0 if matches else 1,
        "stdout_preview": matches,
        "stdout_line_count": len(matches),
        "stderr_preview": [],
        "truncated": len(matches) >= 60,
    }


def is_private_runtime_file(path: Path, *, index_filename: str) -> bool:
    parts = set(path.parts)
    return "__pycache__" in parts or path.name == index_filename or path.suffix.lower() in {".pyc", ".sqlite"}


__all__ = [
    "display_command",
    "is_private_runtime_file",
    "python_file_inventory",
    "python_text_search",
    "run_read_only_command",
    "run_read_only_validation",
    "validation_roots",
    "validation_terms",
]
