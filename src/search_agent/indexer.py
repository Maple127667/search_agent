from __future__ import annotations

from pathlib import Path
import json
import sqlite3

from .models import Attributes, Manifest, stable_id


INDEX_FILENAME = "index.sqlite"


def build_index(normalized_root: str | Path) -> Path:
    root = Path(normalized_root).resolve()
    db_path = root / INDEX_FILENAME
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        _create_schema(conn)
        used_chunk_ids: set[str] = set()
        for manifest_path in sorted(root.rglob("*.manifest.json")):
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = Manifest.from_dict(data)
            attributes = _read_attributes(root, manifest)
            _insert_file(conn, manifest, manifest_path.relative_to(root).as_posix(), attributes)
            if attributes:
                _insert_attributes(conn, manifest, attributes, used_chunk_ids=used_chunk_ids)
        conn.commit()
    finally:
        conn.close()
    return db_path


def inspect_path(normalized_root: str | Path, path: str) -> dict:
    root = Path(normalized_root).resolve()
    query_path = path.replace("\\", "/").strip("/")
    for manifest_path in sorted(root.rglob("*.manifest.json")):
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = Manifest.from_dict(data)
        if query_path in {manifest.source_path, manifest.normalized_path, manifest_path.relative_to(root).as_posix()}:
            attributes = _read_attributes(root, manifest)
            return {
                "manifest": manifest.to_dict(),
                "attributes": attributes.to_dict() if attributes else None,
                "manifest_path": manifest_path.relative_to(root).as_posix(),
            }
    raise FileNotFoundError(path)


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE files (
            source_path TEXT PRIMARY KEY,
            normalized_path TEXT NOT NULL,
            manifest_path TEXT NOT NULL,
            attributes_path TEXT,
            file_type TEXT,
            status TEXT,
            summary TEXT,
            size INTEGER,
            mtime_ns INTEGER,
            evidence_type TEXT
        );

        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            normalized_path TEXT NOT NULL,
            span TEXT,
            text TEXT,
            summary TEXT,
            evidence_type TEXT,
            tags TEXT
        );

        CREATE VIRTUAL TABLE fts_chunks USING fts5(
            chunk_id UNINDEXED,
            source_path,
            normalized_path,
            text,
            summary,
            tags,
            tokenize = 'unicode61'
        );

        CREATE TABLE symbols (
            source_path TEXT NOT NULL,
            symbol TEXT NOT NULL,
            kind TEXT DEFAULT 'symbol',
            line INTEGER DEFAULT 0
        );

        CREATE TABLE tags (
            source_path TEXT NOT NULL,
            tag TEXT NOT NULL
        );

        CREATE TABLE citations (
            citation_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            normalized_path TEXT NOT NULL,
            span TEXT,
            label TEXT
        );

        CREATE INDEX idx_chunks_source ON chunks(source_path);
        CREATE INDEX idx_symbols_symbol ON symbols(symbol);
        CREATE INDEX idx_tags_tag ON tags(tag);
        """
    )


def _read_attributes(root: Path, manifest: Manifest) -> Attributes | None:
    if not manifest.attributes_path:
        return None
    path = root / manifest.attributes_path
    if not path.exists():
        return None
    return Attributes.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _insert_file(conn: sqlite3.Connection, manifest: Manifest, manifest_path: str, attributes: Attributes | None) -> None:
    evidence_type = attributes.chunks[0].evidence_type if attributes and attributes.chunks else ""
    conn.execute(
        """
        INSERT INTO files (
            source_path, normalized_path, manifest_path, attributes_path, file_type, status,
            summary, size, mtime_ns, evidence_type
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            manifest.source_path,
            manifest.normalized_path,
            manifest_path,
            manifest.attributes_path,
            manifest.file_type,
            manifest.status,
            manifest.summary,
            manifest.size,
            manifest.mtime_ns,
            evidence_type,
        ),
    )
    for tag in manifest.tags:
        conn.execute("INSERT INTO tags (source_path, tag) VALUES (?, ?)", (manifest.source_path, tag))


def _insert_attributes(conn: sqlite3.Connection, manifest: Manifest, attributes: Attributes, *, used_chunk_ids: set[str]) -> None:
    inserted: set[tuple[str, str]] = set()
    for item in attributes.symbol_details:
        symbol = str(item.get("name") or "")
        kind = str(item.get("kind") or "symbol")
        line = int(item.get("line") or 0)
        if not symbol:
            continue
        inserted.add((kind, symbol))
        conn.execute(
            "INSERT INTO symbols (source_path, symbol, kind, line) VALUES (?, ?, ?, ?)",
            (manifest.source_path, symbol, kind, line),
        )
    for symbol in attributes.symbols:
        if ("symbol", symbol) not in inserted:
            conn.execute("INSERT INTO symbols (source_path, symbol, kind, line) VALUES (?, ?, 'symbol', 0)", (manifest.source_path, symbol))
    for item in attributes.imports:
        if ("import", item) not in inserted:
            conn.execute("INSERT INTO symbols (source_path, symbol, kind, line) VALUES (?, ?, 'import', 0)", (manifest.source_path, item))
    for item in attributes.config_keys:
        if ("config_key", item) not in inserted:
            conn.execute("INSERT INTO symbols (source_path, symbol, kind, line) VALUES (?, ?, 'config_key', 0)", (manifest.source_path, item))
    for tag in attributes.tags:
        conn.execute("INSERT INTO tags (source_path, tag) VALUES (?, ?)", (manifest.source_path, tag))
    for chunk in attributes.chunks:
        chunk_id = _unique_chunk_id(chunk.chunk_id, chunk, used_chunk_ids)
        tags = " ".join(chunk.tags)
        conn.execute(
            """
            INSERT INTO chunks (
                chunk_id, source_path, normalized_path, span, text, summary, evidence_type, tags
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                chunk.source_path,
                chunk.normalized_path,
                chunk.span,
                chunk.text,
                chunk.summary,
                chunk.evidence_type,
                tags,
            ),
        )
        conn.execute(
            """
            INSERT INTO fts_chunks (chunk_id, source_path, normalized_path, text, summary, tags)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (chunk_id, chunk.source_path, chunk.normalized_path, chunk.text, chunk.summary, tags),
        )
        conn.execute(
            """
            INSERT INTO citations (citation_id, source_path, normalized_path, span, label)
            VALUES (?, ?, ?, ?, ?)
            """,
            (chunk_id, chunk.source_path, chunk.normalized_path, chunk.span, f"{chunk.source_path} {chunk.span}"),
        )


def _unique_chunk_id(chunk_id: str, chunk: object, used_chunk_ids: set[str]) -> str:
    if chunk_id not in used_chunk_ids:
        used_chunk_ids.add(chunk_id)
        return chunk_id
    base = f"{chunk_id}:{getattr(chunk, 'source_path', '')}:{getattr(chunk, 'normalized_path', '')}:{getattr(chunk, 'span', '')}:{getattr(chunk, 'text', '')}"
    for index in range(1, 10000):
        candidate = stable_id(f"{base}:{index}", prefix="chk_")
        if candidate not in used_chunk_ids:
            used_chunk_ids.add(candidate)
            return candidate
    raise RuntimeError(f"Unable to allocate unique chunk id for {chunk_id}")
