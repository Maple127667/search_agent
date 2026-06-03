from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import json
import os
import tomllib


DEFAULT_CONFIG_PATH = Path("config.toml")


def read_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        return {}
    data = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, dict) else {}


def write_config(path: str | Path, data: dict[str, Any]) -> None:
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(_to_toml(_clean_config(data)), encoding="utf-8")


def update_config(path: str | Path, patch: dict[str, Any]) -> dict[str, Any]:
    data = read_config(path)
    _deep_update(data, patch)
    write_config(path, data)
    return data


def replace_config_section(path: str | Path, section: str, values: dict[str, Any]) -> dict[str, Any]:
    data = read_config(path)
    data[section] = values
    write_config(path, data)
    return data


def ensure_config(path: str | Path, defaults: dict[str, Any]) -> dict[str, Any]:
    data = read_config(path)
    _deep_fill(data, defaults)
    write_config(path, data)
    return data


def read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    if path.suffix.casefold() == ".toml":
        return config_to_env(read_config(path))
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def read_runtime_env(*, env_file: str | Path | None = ".env", config_file: str | Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    if env_file is not None:
        env.update(read_env_file(Path(env_file)))
    if config_file is not None:
        env.update(config_to_env(read_config(config_file)))
    return env


def config_to_env(data: dict[str, Any]) -> dict[str, str]:
    env: dict[str, str] = {}
    models = _dict(data.get("models"))
    deepseek = _dict(models.get("deepseek"))
    vision = _dict(models.get("vision"))
    web_search = _dict(data.get("web_search"))

    _set_env(env, "DEEPSEEK_API_KEY", deepseek.get("api_key"))
    _set_env(env, "DEEPSEEK_BASE_URL", deepseek.get("base_url"))
    _set_env(env, "DEEPSEEK_MODEL", deepseek.get("model"))
    _set_env(env, "DEEPSEEK_PLANNER_MODEL", deepseek.get("planner_model"))
    _set_env(env, "DEEPSEEK_ANSWER_MODEL", deepseek.get("answer_model"))
    _set_env(env, "VISION_API_KEY", vision.get("api_key"))
    _set_env(env, "VISION_BASE_URL", vision.get("base_url"))
    _set_env(env, "VISION_MODEL", vision.get("model"))
    _set_env(env, "WEB_SEARCH_ENABLED", web_search.get("enabled"))
    _set_env(env, "WEB_SEARCH_PROVIDER", web_search.get("provider"))
    _set_env(env, "WEB_SEARCH_TIMEOUT_SECONDS", web_search.get("timeout_seconds"))
    return env


def model_patch_from_env_updates(updates: dict[str, str | None]) -> dict[str, Any]:
    patch: dict[str, Any] = {"models": {"deepseek": {}, "vision": {}}, "web_search": {}}
    mapping: dict[str, tuple[str, ...]] = {
        "DEEPSEEK_API_KEY": ("models", "deepseek", "api_key"),
        "DEEPSEEK_BASE_URL": ("models", "deepseek", "base_url"),
        "DEEPSEEK_MODEL": ("models", "deepseek", "model"),
        "DEEPSEEK_PLANNER_MODEL": ("models", "deepseek", "planner_model"),
        "DEEPSEEK_ANSWER_MODEL": ("models", "deepseek", "answer_model"),
        "VISION_API_KEY": ("models", "vision", "api_key"),
        "VISION_BASE_URL": ("models", "vision", "base_url"),
        "VISION_MODEL": ("models", "vision", "model"),
        "WEB_SEARCH_ENABLED": ("web_search", "enabled"),
        "WEB_SEARCH_PROVIDER": ("web_search", "provider"),
        "WEB_SEARCH_TIMEOUT_SECONDS": ("web_search", "timeout_seconds"),
    }
    for key, value in updates.items():
        if value is None or not str(value).strip():
            continue
        _set_nested(patch, mapping[key], _coerce_config_value(key, value))
    return _drop_empty_dicts(patch)


def ui_config(data: dict[str, Any]) -> dict[str, Any]:
    ui = _dict(data.get("ui"))
    process = _dict(ui.get("process_center"))
    return {
        "theme": str(ui.get("theme") or "gradient-white"),
        "files_panel_width": _optional_int(ui.get("files_panel_width")),
        "process_center": {
            "left": _optional_float(process.get("left")),
            "top": _optional_float(process.get("top")),
        },
    }


def ui_patch(payload: dict[str, Any]) -> dict[str, Any]:
    ui: dict[str, Any] = {}
    if "theme" in payload and payload["theme"] is not None:
        ui["theme"] = str(payload["theme"]).strip()
    if "files_panel_width" in payload:
        width = _optional_int(payload.get("files_panel_width"))
        if width is not None:
            ui["files_panel_width"] = width
    if isinstance(payload.get("process_center"), dict):
        process: dict[str, Any] = {}
        left = _optional_float(payload["process_center"].get("left"))
        top = _optional_float(payload["process_center"].get("top"))
        if left is not None:
            process["left"] = left
        if top is not None:
            process["top"] = top
        if process:
            ui["process_center"] = process
    return {"ui": ui} if ui else {}


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _set_env(env: dict[str, str], key: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        env[key] = "true" if value else "false"
        return
    text = str(value).strip()
    if text:
        env[key] = text


def _set_nested(target: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current = target
    for key in path[:-1]:
        current = current.setdefault(key, {})
    current[path[-1]] = value


def _deep_update(target: dict[str, Any], patch: dict[str, Any]) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)


def _deep_fill(target: dict[str, Any], defaults: dict[str, Any]) -> None:
    for key, value in defaults.items():
        if isinstance(value, dict):
            current = target.setdefault(key, {})
            if isinstance(current, dict):
                _deep_fill(current, value)
            continue
        if key not in target:
            target[key] = deepcopy(value)


def _drop_empty_dicts(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {key: _drop_empty_dicts(item) for key, item in value.items()}
        return {key: item for key, item in cleaned.items() if item != {}}
    return value


def _coerce_config_value(key: str, value: str) -> str | bool | int:
    text = str(value).strip()
    if key == "WEB_SEARCH_ENABLED":
        return text.casefold() in {"1", "true", "yes", "on"}
    if key == "WEB_SEARCH_TIMEOUT_SECONDS":
        try:
            return int(text)
        except ValueError:
            return text
    return text


def _clean_config(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean_config(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_clean_config(item) for item in value if item is not None]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _to_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    _write_table(lines, [], data)
    return "\n".join(lines).rstrip() + "\n"


def _write_table(lines: list[str], path: list[str], data: dict[str, Any]) -> None:
    scalars = {key: value for key, value in data.items() if not isinstance(value, dict)}
    tables = {key: value for key, value in data.items() if isinstance(value, dict)}
    if path:
        if lines and lines[-1] != "":
            lines.append("")
        lines.append(f"[{'.'.join(path)}]")
    for key, value in scalars.items():
        lines.append(f"{key} = {_toml_value(value)}")
    for key, value in tables.items():
        _write_table(lines, [*path, key], value)


def _toml_value(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
