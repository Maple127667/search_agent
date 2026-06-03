from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request


class ChatClient:
    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str:
        raise NotImplementedError


class OpenAICompatibleClient(ChatClient):
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        usage_callback: Callable[[dict[str, Any]], None] | None = None,
        task_category: str = "",
        stage: str = "",
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.usage_callback = usage_callback
        self.task_category = task_category
        self.stage = stage

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | Path | None = ".env",
        key_prefix: str = "VISION",
        fallback_prefix: str = "DEEPSEEK",
        default_model: str = "deepseek-v4-pro",
        model_key: str | None = None,
        usage_callback: Callable[[dict[str, Any]], None] | None = None,
        task_category: str = "",
        stage: str = "",
    ) -> "OpenAICompatibleClient":
        env = dict(os.environ)
        if env_file is not None:
            env.update(read_env_file(Path(env_file)))
        api_key = env.get(f"{key_prefix}_API_KEY", "").strip() or env.get(f"{fallback_prefix}_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(f"{key_prefix}_API_KEY or {fallback_prefix}_API_KEY is not configured")
        if api_key.startswith(("http://", "https://")):
            raise RuntimeError(f"{key_prefix}_API_KEY or {fallback_prefix}_API_KEY looks like a URL, not an API key")
        base_url = (
            env.get(f"{key_prefix}_BASE_URL", "").strip()
            or env.get(f"{fallback_prefix}_BASE_URL", "https://api.deepseek.com").strip()
        )
        model = ""
        if model_key:
            model = env.get(model_key, "").strip()
        model = model or env.get(f"{key_prefix}_MODEL", "").strip() or env.get(f"{fallback_prefix}_MODEL", default_model).strip()
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            usage_callback=usage_callback,
            task_category=task_category,
            stage=stage,
        )

    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM API request failed: {exc}") from exc
        data = json.loads(body)
        if self.usage_callback is not None and isinstance(data.get("usage"), dict):
            self.usage_callback(
                {
                    "usage": data["usage"],
                    "model": str(data.get("model") or self.model),
                    "task_category": self.task_category,
                    "stage": self.stage,
                }
            )
        return data["choices"][0]["message"]["content"]


def image_content_part(path: str | Path, *, detail: str = "low") -> dict:
    image_path = Path(path)
    mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}", "detail": detail}}


def read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values
