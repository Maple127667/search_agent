"""Commands and outcomes for immutable index snapshot construction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from search_agent.domain import Snapshot, SourceRevision


class IndexBuildStatus(StrEnum):
    BUILT = "built"
    REUSED = "reused"


@dataclass(frozen=True, slots=True)
class BuildIndex:
    revisions: tuple[SourceRevision, ...]
    activate: bool = True
    build_vector: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "revisions", tuple(self.revisions))
        if not self.revisions:
            raise ValueError("index build requires at least one source revision")
        source_ids = [revision.source_id for revision in self.revisions]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("index build accepts one revision per source")


@dataclass(frozen=True, slots=True)
class IndexBuildResult:
    status: IndexBuildStatus
    snapshot: Snapshot
    node_count: int
    vectorized: bool

