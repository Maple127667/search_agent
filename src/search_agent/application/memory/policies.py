"""Default decay and expiry profiles for each memory temperature."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from search_agent.domain import MemoryKind, RetentionPolicy


@dataclass(frozen=True, slots=True)
class MemoryPolicySet:
    working: RetentionPolicy = field(
        default_factory=lambda: RetentionPolicy(
            half_life=timedelta(hours=2), minimum_salience=0.15, access_boost=0.1
        )
    )
    episodic: RetentionPolicy = field(
        default_factory=lambda: RetentionPolicy(
            half_life=timedelta(days=30), minimum_salience=0.1, access_boost=0.06
        )
    )
    semantic: RetentionPolicy = field(
        default_factory=lambda: RetentionPolicy(
            half_life=timedelta(days=180), minimum_salience=0.05, access_boost=0.03
        )
    )
    working_ttl: timedelta = timedelta(hours=4)

    def retention_for(self, kind: MemoryKind) -> RetentionPolicy:
        return {
            MemoryKind.WORKING: self.working,
            MemoryKind.EPISODIC: self.episodic,
            MemoryKind.SEMANTIC: self.semantic,
        }[kind]

    def default_ttl_for(self, kind: MemoryKind) -> timedelta | None:
        return self.working_ttl if kind is MemoryKind.WORKING else None

