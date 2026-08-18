"""Answer prompt construction honors the configured output token cap."""

from __future__ import annotations

import pytest

from search_agent.application.answering import AnswerPromptBuilder
from search_agent.domain import Query, QueryIntent

from .fakes import prepared


def _query() -> Query:
    return Query("query-1", "How often is recovery drilled?", QueryIntent.LOOKUP)


def test_default_builder_uses_upstream_cap() -> None:
    request = AnswerPromptBuilder().build(_query(), prepared().evidence)
    assert request.max_output_tokens == 8_192


def test_configured_cap_is_applied_to_requests() -> None:
    builder = AnswerPromptBuilder(max_output_tokens=16_384)
    request = builder.build(_query(), prepared().evidence)
    assert request.max_output_tokens == 16_384
    assert request.temperature == 0.0


def test_rejects_non_positive_cap() -> None:
    with pytest.raises(ValueError, match="max_output_tokens"):
        AnswerPromptBuilder(max_output_tokens=0)
