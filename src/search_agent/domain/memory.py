"""Short- and long-term memory records with explicit retention semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from math import exp, log

from ._validation import Metadata, as_utc, freeze_metadata, require_non_blank, require_ratio


class MemoryKind(StrEnum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class MemoryProvenance(StrEnum):
    USER_ASSERTED = "user_asserted"
    OBSERVED = "observed"
    DERIVED = "derived"
    IMPORTED = "imported"


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    half_life: timedelta
    minimum_salience: float = 0.1
    access_boost: float = 0.05

    def __post_init__(self) -> None:
        if self.half_life <= timedelta(0):
            raise ValueError("half_life must be positive")
        require_ratio(self.minimum_salience, "minimum_salience")
        require_ratio(self.access_boost, "access_boost")


@dataclass(frozen=True, slots=True)
class MemoryItem:
    memory_id: str
    kind: MemoryKind
    content: str
    provenance: MemoryProvenance
    created_at: datetime
    last_accessed_at: datetime
    salience: float
    confidence: float
    priority_weight: float = 1.0
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)
    expires_at: datetime | None = None
    pinned: bool = False
    metadata: Metadata = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "memory_id", require_non_blank(self.memory_id, "memory_id"))
        object.__setattr__(self, "content", require_non_blank(self.content, "content"))
        object.__setattr__(self, "created_at", as_utc(self.created_at, "created_at"))
        object.__setattr__(
            self, "last_accessed_at", as_utc(self.last_accessed_at, "last_accessed_at")
        )
        if self.last_accessed_at < self.created_at:
            raise ValueError("last_accessed_at must not precede created_at")
        require_ratio(self.salience, "salience")
        require_ratio(self.confidence, "confidence")
        if not 0.0 <= self.priority_weight <= 2.0:
            raise ValueError("priority_weight must be between 0 and 2")
        object.__setattr__(
            self,
            "evidence_ids",
            tuple(
                dict.fromkeys(
                    require_non_blank(evidence_id, "evidence_id")
                    for evidence_id in self.evidence_ids
                )
            ),
        )
        if self.expires_at is not None:
            object.__setattr__(self, "expires_at", as_utc(self.expires_at, "expires_at"))
            if self.expires_at <= self.created_at:
                raise ValueError("expires_at must follow created_at")
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))

    def effective_salience(self, now: datetime, policy: RetentionPolicy) -> float:
        current = as_utc(now, "now")
        elapsed = max(current - self.last_accessed_at, timedelta(0))
        half_lives = elapsed.total_seconds() / policy.half_life.total_seconds()
        decay = exp(-log(2.0) * half_lives)
        return min(1.0, self.salience * decay * self.priority_weight)

    def should_forget(self, now: datetime, policy: RetentionPolicy) -> bool:
        current = as_utc(now, "now")
        if self.pinned:
            return False
        if self.expires_at is not None and current >= self.expires_at:
            return True
        return self.effective_salience(current, policy) < policy.minimum_salience

