from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from threading import RLock
from typing import Any
import json

from .models import utc_now


TOKEN_USAGE_PATH = "_agent_workspace/logs/llm_token_usage.jsonl"
_LOCK = RLock()


def record_token_usage(
    normalized_root: str | Path,
    *,
    task_category: str,
    model: str,
    usage: dict[str, Any],
    stage: str = "",
) -> None:
    prompt_tokens = _int_usage(usage, "prompt_tokens")
    completion_tokens = _int_usage(usage, "completion_tokens")
    total_tokens = _int_usage(usage, "total_tokens") or prompt_tokens + completion_tokens
    if total_tokens <= 0 and prompt_tokens <= 0 and completion_tokens <= 0:
        return
    root = Path(normalized_root)
    path = root / TOKEN_USAGE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "created_at": utc_now(),
        "task_category": task_category or "unknown",
        "model": model or "unknown",
        "stage": stage or "",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    with _LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def token_usage_summary(normalized_root: str | Path) -> dict[str, Any]:
    path = Path(normalized_root) / TOKEN_USAGE_PATH
    by_task: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_model: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_task_model: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(_empty_bucket))
    recent: list[dict[str, Any]] = []
    event_count = 0
    if path.exists():
        with _LOCK:
            lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_count += 1
            task = str(event.get("task_category") or "unknown")
            model = str(event.get("model") or "unknown")
            prompt = int(event.get("prompt_tokens") or 0)
            completion = int(event.get("completion_tokens") or 0)
            total = int(event.get("total_tokens") or 0)
            _add_bucket(by_task[task], prompt, completion, total)
            _add_bucket(by_model[model], prompt, completion, total)
            _add_bucket(by_task_model[task][model], prompt, completion, total)
            recent.append(event)
    return {
        "path": TOKEN_USAGE_PATH,
        "event_count": event_count,
        "total": _sum_buckets(by_task.values()),
        "by_task": dict(sorted(by_task.items())),
        "by_model": dict(sorted(by_model.items())),
        "by_task_model": {
            task: dict(sorted(models.items()))
            for task, models in sorted(by_task_model.items())
        },
        "recent": recent[-20:],
    }


def _empty_bucket() -> dict[str, int]:
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _add_bucket(bucket: dict[str, int], prompt: int, completion: int, total: int) -> None:
    bucket["calls"] += 1
    bucket["prompt_tokens"] += prompt
    bucket["completion_tokens"] += completion
    bucket["total_tokens"] += total


def _sum_buckets(buckets: Any) -> dict[str, int]:
    total = _empty_bucket()
    for bucket in buckets:
        total["calls"] += int(bucket.get("calls") or 0)
        total["prompt_tokens"] += int(bucket.get("prompt_tokens") or 0)
        total["completion_tokens"] += int(bucket.get("completion_tokens") or 0)
        total["total_tokens"] += int(bucket.get("total_tokens") or 0)
    return total


def _int_usage(usage: dict[str, Any], key: str) -> int:
    value = usage.get(key)
    if value is None and key == "prompt_tokens":
        value = usage.get("input_tokens")
    if value is None and key == "completion_tokens":
        value = usage.get("output_tokens")
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
