"""Answer generation command."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.application.evidence import PreparedEvidence
from search_agent.domain import Query


@dataclass(frozen=True, slots=True)
class GenerateAnswer:
    query: Query
    prepared: PreparedEvidence

