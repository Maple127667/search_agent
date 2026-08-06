"""Query execution command."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.domain import Query, RetrievalPlan


@dataclass(frozen=True, slots=True)
class Retrieve:
    query: Query
    plan: RetrievalPlan | None = None

