from __future__ import annotations

from typing import Any, Callable


ToolProgressCallback = Callable[[dict[str, Any]], None]


class ToolProgressList(list[dict[str, Any]]):
    def __init__(self, progress_callback: ToolProgressCallback | None = None) -> None:
        super().__init__()
        self._progress_callback = progress_callback
        self._sequence = 0

    def append(self, item: dict[str, Any]) -> None:  # type: ignore[override]
        super().append(item)
        self._emit(item)

    def extend(self, items: list[dict[str, Any]]) -> None:  # type: ignore[override]
        for item in items:
            self.append(item)

    def insert(self, index: int, item: dict[str, Any]) -> None:  # type: ignore[override]
        super().insert(index, item)
        self._emit(item)

    def _emit(self, item: dict[str, Any]) -> None:
        if self._progress_callback is None or not isinstance(item, dict):
            return
        self._sequence += 1
        try:
            self._progress_callback(
                {
                    "type": "tool_call",
                    "sequence": self._sequence,
                    "tool_call": compact_progress_tool_call(item),
                }
            )
        except Exception:
            pass


def compact_progress_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    return {
        "round": call.get("round"),
        "name": str(call.get("name") or ""),
        "args": compact_progress_value(call.get("args", {}), max_text=900),
        "result": compact_progress_value(call.get("result", {}), max_text=1400),
    }


def compact_progress_value(value: Any, *, max_text: int) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 24:
                result["..."] = "truncated"
                break
            result[str(key)] = compact_progress_value(item, max_text=max(120, max_text // 2))
        return result
    if isinstance(value, list):
        result = [compact_progress_value(item, max_text=max(120, max_text // 2)) for item in value[:12]]
        if len(value) > 12:
            result.append({"...": f"{len(value) - 12} more"})
        return result
    if isinstance(value, str):
        text = value.replace("\r", "\n")
        return text if len(text) <= max_text else text[: max_text - 1] + "…"
    return value


__all__ = [
    "ToolProgressCallback",
    "ToolProgressList",
    "compact_progress_tool_call",
    "compact_progress_value",
]
