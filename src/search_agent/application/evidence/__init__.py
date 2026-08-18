"""Citation-ready evidence selection and reranking."""

from .commands import PrepareEvidence, ReadDocuments
from .documents import (
    DocumentReadError,
    DocumentReadingPolicy,
    DocumentReadingService,
)
from .relevance import RelevanceGate, RelevanceOutcome
from .reranking import EvidenceReranker, RerankOutcome, RerankPolicy
from .results import (
    EvidenceDiagnostics,
    EvidenceReadiness,
    PreparedEvidence,
    ScoredCandidate,
)
from .selection import EvidencePolicy, EvidenceSelector, SelectionResult
from .service import EvidenceService

__all__ = [
    "DocumentReadError",
    "DocumentReadingPolicy",
    "DocumentReadingService",
    "EvidenceDiagnostics",
    "EvidencePolicy",
    "EvidenceReadiness",
    "EvidenceReranker",
    "EvidenceSelector",
    "EvidenceService",
    "PrepareEvidence",
    "PreparedEvidence",
    "ReadDocuments",
    "RelevanceGate",
    "RelevanceOutcome",
    "RerankOutcome",
    "RerankPolicy",
    "ScoredCandidate",
    "SelectionResult",
]

