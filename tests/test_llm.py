from __future__ import annotations

import json

from search_agent.llm import OpenAICompatibleClient


class _FakeHTTPResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return json.dumps(
            {
                "model": "usage-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
            }
        ).encode("utf-8")


def test_openai_compatible_client_reports_token_usage(monkeypatch) -> None:
    events = []
    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kwargs: _FakeHTTPResponse())
    client = OpenAICompatibleClient(
        api_key="sk-test",
        base_url="https://example.test",
        model="configured-model",
        usage_callback=events.append,
        task_category="qa",
        stage="answer",
    )

    assert client.chat([{"role": "user", "content": "hello"}]) == "ok"
    assert events == [
        {
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
            "model": "usage-model",
            "task_category": "qa",
            "stage": "answer",
        }
    ]
