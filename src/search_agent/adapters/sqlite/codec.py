"""Explicit SQLite row codecs keep persistence details out of domain objects."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime

from search_agent.domain import (
    ContentFingerprint,
    EvidenceView,
    KnowledgeNode,
    Locator,
    NodeKind,
    Snapshot,
    SnapshotState,
    Source,
    SourceKind,
    SourceRevision,
)


def dump_pairs(value: tuple[tuple[str, str], ...]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_pairs(value: str) -> tuple[tuple[str, str], ...]:
    return tuple((str(key), str(item)) for key, item in json.loads(value))


def dump_strings(value: tuple[str, ...]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_strings(value: str) -> tuple[str, ...]:
    return tuple(str(item) for item in json.loads(value))


def source_from_row(row: sqlite3.Row) -> Source:
    return Source(
        row["source_id"],
        row["uri"],
        SourceKind(row["kind"]),
        row["display_name"],
        row["media_type"],
        load_pairs(row["metadata_json"]),
    )


def revision_from_row(row: sqlite3.Row) -> SourceRevision:
    modified = row["source_modified_at"]
    return SourceRevision(
        row["revision_id"],
        row["source_id"],
        ContentFingerprint(row["fingerprint_algorithm"], row["fingerprint_digest"]),
        datetime.fromisoformat(row["observed_at"]),
        row["byte_size"],
        row["extractor_version"],
        None if modified is None else datetime.fromisoformat(modified),
    )


def locator_from_row(row: sqlite3.Row) -> Locator:
    return Locator(
        source_id=row["source_id"],
        revision_id=row["revision_id"],
        uri=row["uri"],
        section_path=load_strings(row["section_path_json"]),
        page_number=row["page_number"],
        line_start=row["line_start"],
        line_end=row["line_end"],
        char_start=row["char_start"],
        char_end=row["char_end"],
    )


def node_from_row(row: sqlite3.Row) -> KnowledgeNode:
    return KnowledgeNode(
        node_id=row["node_id"],
        kind=NodeKind(row["kind"]),
        text=row["text"],
        locator=locator_from_row(row),
        ordinal=row["ordinal"],
        parent_id=row["parent_id"],
        title=row["title"],
        metadata=load_pairs(row["metadata_json"]),
    )


def view_from_row(row: sqlite3.Row) -> EvidenceView:
    return EvidenceView(row["node_id"], row["text"], locator_from_row(row), row["title"])


def snapshot_from_rows(row: sqlite3.Row, revisions: tuple[SourceRevision, ...]) -> Snapshot:
    return Snapshot(
        row["snapshot_id"],
        datetime.fromisoformat(row["created_at"]),
        SnapshotState(row["state"]),
        revisions,
    )

