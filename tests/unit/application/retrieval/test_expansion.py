import asyncio
import json

from search_agent.application.retrieval.expansion import (
    QueryExpander,
    QueryExpansionResult,
)
from search_agent.ports import LanguageModelPort, ModelRequest, ModelResponse


class StubModel:
    """Minimal LanguageModelPort double returning a fixed response, delay, or error."""

    model_id = "stub-expander"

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


def test_expand_success() -> None:
    model = StubModel(json.dumps({"terms": ["refund", "money back"]}))
    expander = QueryExpander(model)

    result = asyncio.run(expander.expand("退款政策"))

    assert isinstance(model, LanguageModelPort)
    assert isinstance(result, QueryExpansionResult)
    assert result.used is True
    assert result.original_text == "退款政策"
    assert "refund" in result.expanded_text
    assert "money back" in result.expanded_text
    assert result.terms == ("refund", "money back")
    assert result.error is None


def test_expand_short_query_skipped() -> None:
    model = StubModel(json.dumps({"terms": ["unexpected"]}))
    expander = QueryExpander(model)

    result = asyncio.run(expander.expand("ab"))

    assert result.used is False
    assert result.expanded_text == "ab"
    assert result.original_text == "ab"
    assert result.terms == ()
    assert result.error is None
    assert model.requests == []


def test_expand_timeout_failsafe() -> None:
    model = StubModel("ignored", delay=1.0)
    expander = QueryExpander(model, timeout_ms=50)

    result = asyncio.run(expander.expand("refund policy"))

    assert result.used is False
    assert result.expanded_text == "refund policy"
    assert result.terms == ()
    assert result.error is not None
    assert "timed out" in result.error


def test_expand_model_error_failsafe() -> None:
    model = StubModel("ignored", error=RuntimeError("gateway unavailable"))
    expander = QueryExpander(model)

    result = asyncio.run(expander.expand("refund policy"))

    assert result.used is False
    assert result.expanded_text == "refund policy"
    assert result.terms == ()
    assert result.error is not None
    assert "gateway unavailable" in result.error


def test_expand_invalid_json_failsafe() -> None:
    model = StubModel("not json")
    expander = QueryExpander(model)

    result = asyncio.run(expander.expand("refund policy"))

    assert result.used is False
    assert result.expanded_text == "refund policy"
    assert result.terms == ()
    assert result.error is not None


def test_expand_empty_terms_returns_unused() -> None:
    model = StubModel(json.dumps({"terms": []}))
    expander = QueryExpander(model)

    result = asyncio.run(expander.expand("refund policy"))

    assert result.used is False
    assert result.expanded_text == "refund policy"
    assert result.terms == ()
    assert result.error is None


def test_expand_expanded_text_format() -> None:
    terms = ["money back", "reimbursement"]
    model = StubModel(json.dumps({"terms": terms}))
    expander = QueryExpander(model)

    result = asyncio.run(expander.expand("refund policy"))

    assert result.used is True
    assert result.expanded_text == "refund policy" + " " + " ".join(terms)
    assert result.expanded_text == "refund policy money back reimbursement"


def test_expand_no_duplicate_original() -> None:
    """The original query is prepended verbatim; only distinct synonyms land in terms."""
    model = StubModel(json.dumps({"terms": ["money back", "reimbursement"]}))
    expander = QueryExpander(model)

    result = asyncio.run(expander.expand("refund policy"))

    assert result.used is True
    assert "refund policy" not in result.terms
    assert all(term not in {"refund", "policy"} for term in result.terms)
    assert result.expanded_text.startswith("refund policy ")
    parts = result.expanded_text.split(" ")
    assert parts[:2] == ["refund", "policy"]
    assert parts[2:] == ["money", "back", "reimbursement"]
