from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

import pytest

from search_agent.interfaces.serialization import to_primitive


class State(StrEnum):
    READY = "ready"


@dataclass
class Example:
    state: State
    when: datetime
    values: tuple[int, ...]


def test_serializes_nested_application_values() -> None:
    value = Example(State.READY, datetime(2026, 1, 1, tzinfo=UTC), (1, 2))

    assert to_primitive(value) == {
        "state": "ready",
        "when": "2026-01-01T00:00:00+00:00",
        "values": [1, 2],
    }
    assert to_primitive({"items": {"a", "b"}}) in (
        {"items": ["a", "b"]},
        {"items": ["b", "a"]},
    )
    with pytest.raises(TypeError, match="cannot serialize"):
        to_primitive(object())

