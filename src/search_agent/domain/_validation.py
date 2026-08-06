"""Small validation helpers shared by immutable domain objects."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from typing import TypeAlias

Metadata: TypeAlias = tuple[tuple[str, str], ...]


def require_non_blank(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be blank")
    return normalized


def require_ratio(value: float, field_name: str) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{field_name} must be between 0 and 1")
    return value


def as_utc(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


def freeze_metadata(
    value: Mapping[str, str] | Iterable[tuple[str, str]] | None = None,
) -> Metadata:
    if value is None:
        return ()
    pairs = value.items() if isinstance(value, Mapping) else value
    normalized: dict[str, str] = {}
    for raw_key, raw_value in pairs:
        key = require_non_blank(str(raw_key), "metadata key")
        normalized[key] = str(raw_value)
    return tuple(sorted(normalized.items()))


def stable_id(prefix: str, *parts: str) -> str:
    """Create a deterministic, separator-safe identifier from canonical parts."""

    safe_prefix = require_non_blank(prefix, "prefix").lower().replace(" ", "-")
    digest = sha256()
    for part in parts:
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return f"{safe_prefix}_{digest.hexdigest()[:24]}"
