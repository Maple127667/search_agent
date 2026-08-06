from datetime import UTC, datetime, timedelta

import pytest

from search_agent.domain import MemoryItem, MemoryKind, MemoryProvenance, RetentionPolicy

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def make_memory(**overrides: object) -> MemoryItem:
    values: dict[str, object] = {
        "memory_id": "memory-1",
        "kind": MemoryKind.EPISODIC,
        "content": "The user prefers concise answers.",
        "provenance": MemoryProvenance.USER_ASSERTED,
        "created_at": NOW,
        "last_accessed_at": NOW,
        "salience": 0.8,
        "confidence": 1.0,
    }
    values.update(overrides)
    return MemoryItem(**values)  # type: ignore[arg-type]


def test_memory_salience_halves_after_one_half_life() -> None:
    memory = make_memory()
    policy = RetentionPolicy(half_life=timedelta(days=10), minimum_salience=0.2)

    assert memory.effective_salience(NOW + timedelta(days=10), policy) == pytest.approx(0.4)
    assert memory.should_forget(NOW + timedelta(days=10), policy) is False


def test_priority_weight_supports_manual_bias_without_exceeding_one() -> None:
    memory = make_memory(priority_weight=2.0)
    policy = RetentionPolicy(half_life=timedelta(days=10))

    assert memory.effective_salience(NOW, policy) == 1.0


def test_expired_memory_is_forgotten_unless_pinned() -> None:
    policy = RetentionPolicy(half_life=timedelta(days=10))
    expired_at = NOW + timedelta(days=1)

    assert make_memory(expires_at=expired_at).should_forget(expired_at, policy) is True
    pinned = make_memory(expires_at=expired_at, pinned=True)
    assert pinned.should_forget(expired_at, policy) is False


def test_memory_rejects_invalid_temporal_order() -> None:
    with pytest.raises(ValueError, match="must not precede"):
        make_memory(last_accessed_at=NOW - timedelta(seconds=1))
