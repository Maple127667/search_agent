"""Cold graph projection command and outcome."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.domain import KnowledgeNode


@dataclass(frozen=True, slots=True)
class BuildGraph:
    snapshot_id: str
    nodes: tuple[KnowledgeNode, ...]

    def __post_init__(self) -> None:
        snapshot_id = self.snapshot_id.strip()
        if not snapshot_id:
            raise ValueError("snapshot_id must not be blank")
        object.__setattr__(self, "snapshot_id", snapshot_id)
        object.__setattr__(self, "nodes", tuple(self.nodes))
        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("graph build nodes must have unique identifiers")


@dataclass(frozen=True, slots=True)
class GraphBuildResult:
    snapshot_id: str
    node_count: int
    extracted_count: int
    reused_count: int
    pruned_count: int
    edge_count: int

