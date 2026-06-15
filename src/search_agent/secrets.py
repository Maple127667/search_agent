from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import re

from .models import stable_id, utc_now


SECRETS_DIR = "_agent_workspace/secrets"
SECRETS_FILE = f"{SECRETS_DIR}/secrets.json"

SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\b[A-Za-z0-9_-]*api[_-]?key\s*[:=]\s*[A-Za-z0-9_\-./]{8,}", re.IGNORECASE),
    re.compile(r"\b(?:token|secret)\s*[:=]\s*[A-Za-z0-9_\-./]{12,}", re.IGNORECASE),
)


def looks_like_secret(text: str) -> bool:
    return any(pattern.search(text or "") for pattern in SECRET_PATTERNS)


def save_secret(
    normalized_root: str | Path,
    *,
    name: str,
    value: str,
    scope: str = "general",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    root = Path(normalized_root).resolve()
    name = name.strip()
    value = value.strip()
    if not name:
        raise ValueError("secret name cannot be empty")
    if not value:
        raise ValueError("secret value cannot be empty")
    data = _read_store(root)
    secret_id = stable_id(name.casefold(), prefix="sec_")
    item = {
        "secret_id": secret_id,
        "name": name,
        "scope": scope.strip() or "general",
        "tags": _dedupe(tags or []),
        "value": value,
        "masked_value": mask_secret(value),
        "updated_at": utc_now(),
    }
    created_at = data.get("secrets", {}).get(secret_id, {}).get("created_at")
    item["created_at"] = created_at or item["updated_at"]
    data.setdefault("secrets", {})[secret_id] = item
    _write_store(root, data)
    return _public_secret(item)


def list_secrets(normalized_root: str | Path, *, reveal: bool = False) -> dict[str, Any]:
    root = Path(normalized_root).resolve()
    data = _read_store(root)
    items = [_public_secret(item, reveal=reveal) for item in data.get("secrets", {}).values()]
    items.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return {
        "items": items,
        "count": len(items),
        "store_path": str(root / SECRETS_FILE),
        "permission": "high" if reveal else "low",
    }


def mask_secret(value: str) -> str:
    text = str(value)
    if len(text) <= 8:
        return "*" * len(text)
    return f"{text[:4]}{'*' * max(4, len(text) - 8)}{text[-4:]}"


def redact_secret_text(text: str) -> str:
    redacted = str(text)
    for pattern in SECRET_PATTERNS:
        redacted = pattern.sub(lambda match: mask_secret(match.group(0)), redacted)
    return redacted


def _read_store(root: Path) -> dict[str, Any]:
    path = root / SECRETS_FILE
    if not path.exists():
        return {"version": 1, "secrets": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"version": 1, "secrets": {}}
    if not isinstance(data, dict):
        return {"version": 1, "secrets": {}}
    data.setdefault("version", 1)
    data.setdefault("secrets", {})
    return data


def _write_store(root: Path, data: dict[str, Any]) -> None:
    path = root / SECRETS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _public_secret(item: dict[str, Any], *, reveal: bool = False) -> dict[str, Any]:
    public = {
        "secret_id": item.get("secret_id", ""),
        "name": item.get("name", ""),
        "scope": item.get("scope", "general"),
        "tags": item.get("tags", []),
        "masked_value": item.get("masked_value") or mask_secret(str(item.get("value", ""))),
        "created_at": item.get("created_at"),
        "updated_at": item.get("updated_at"),
    }
    if reveal:
        public["value"] = item.get("value", "")
    return public


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result
