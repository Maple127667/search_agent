"""Tests for the LLM intent classifier."""

from __future__ import annotations

import asyncio
import json

from search_agent.application.retrieval.intent import (
    IntentClassification,
    LLMIntentClassifier,
)
from search_agent.domain.retrieval import QueryIntent
from search_agent.ports import ModelRequest, ModelResponse


class StubModel:
    model_id = "stub-intent"

    def __init__(
        self,
        response_text: str,
        *,
        delay: float = 0.0,
        error: Exception | None = None,
    ) -> None:
        self._response_text = response_text
        self._delay = delay
        self._error = error
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return ModelResponse(self._response_text, self.model_id)


def run(coro):
    return asyncio.run(coro)


def test_classify_catalog() -> None:
    model = StubModel(json.dumps({"intent": "catalog"}))
    classifier = LLMIntentClassifier(model)

    result = run(classifier.classify("帮我看看这个系统里都存了些什么资料"))

    assert result == IntentClassification(QueryIntent.CATALOG, used=True)
    assert result.error is None


def test_classify_lookup_passes_through() -> None:
    model = StubModel(json.dumps({"intent": "lookup"}))
    classifier = LLMIntentClassifier(model)

    result = run(classifier.classify("latex格式有什么要求"))

    assert result.intent is QueryIntent.LOOKUP
    assert result.used is True


def test_classify_every_intent_value() -> None:
    for intent in QueryIntent:
        model = StubModel(json.dumps({"intent": intent.value}))
        classifier = LLMIntentClassifier(model)
        result = run(classifier.classify(f"query for {intent.value}"))
        assert result.intent is intent


def test_classify_timeout_falls_back_to_lookup() -> None:
    model = StubModel("{}", delay=1.0)
    classifier = LLMIntentClassifier(model, timeout_ms=50)

    result = run(classifier.classify("文件库里面有哪些文件"))

    assert result.intent is QueryIntent.LOOKUP
    assert result.used is False
    assert "timed out" in (result.error or "")


def test_classify_model_error_falls_back_to_lookup() -> None:
    model = StubModel("{}", error=RuntimeError("gateway down"))
    classifier = LLMIntentClassifier(model)

    result = run(classifier.classify("anything"))

    assert result.intent is QueryIntent.LOOKUP
    assert result.used is False
    assert "gateway down" in (result.error or "")


def test_classify_invalid_json_falls_back_to_lookup() -> None:
    model = StubModel("not json at all")
    classifier = LLMIntentClassifier(model)

    result = run(classifier.classify("anything"))

    assert result.intent is QueryIntent.LOOKUP
    assert result.used is False


def test_classify_unknown_intent_value_falls_back_to_lookup() -> None:
    model = StubModel(json.dumps({"intent": "chitchat"}))
    classifier = LLMIntentClassifier(model)

    result = run(classifier.classify("anything"))

    assert result.intent is QueryIntent.LOOKUP
    assert result.used is False


def test_prompt_contains_all_intent_values_and_json_gate() -> None:
    model = StubModel(json.dumps({"intent": "lookup"}))
    classifier = LLMIntentClassifier(model)

    run(classifier.classify("any question"))
    (request,) = model.requests
    system = request.messages[0].content
    assert "json" in system.lower()
    for intent in QueryIntent:
        assert intent.value in system
    # The untrusted query rides in the user message, not the system prompt.
    assert "any question" not in system
