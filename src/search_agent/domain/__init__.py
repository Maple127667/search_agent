"""Stable public surface of the Search Agent domain layer."""

from ._validation import Metadata, as_utc, freeze_metadata, stable_id
from .answering import AnswerDraft, Citation, GateDecision, GateStatus
from .knowledge import EvidenceView, KnowledgeNode, Locator, NodeKind
from .memory import MemoryItem, MemoryKind, MemoryProvenance, RetentionPolicy
from .retrieval import (
    Candidate,
    Evidence,
    Query,
    QueryFilter,
    QueryIntent,
    RetrievalPlan,
    RetrievalRoute,
)
from .sources import ContentFingerprint, Snapshot, SnapshotState, Source, SourceKind, SourceRevision

__all__ = [
    "AnswerDraft",
    "Candidate",
    "Citation",
    "ContentFingerprint",
    "Evidence",
    "EvidenceView",
    "GateDecision",
    "GateStatus",
    "KnowledgeNode",
    "Locator",
    "MemoryItem",
    "MemoryKind",
    "MemoryProvenance",
    "Metadata",
    "NodeKind",
    "Query",
    "QueryFilter",
    "QueryIntent",
    "RetentionPolicy",
    "RetrievalPlan",
    "RetrievalRoute",
    "Snapshot",
    "SnapshotState",
    "Source",
    "SourceKind",
    "SourceRevision",
    "as_utc",
    "freeze_metadata",
    "stable_id",
]
