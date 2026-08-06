"""Bounded validation for ZIP-based office documents."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile


@dataclass(frozen=True, slots=True)
class ArchiveSafetyPolicy:
    max_archive_bytes: int = 25_000_000
    max_entries: int = 10_000
    max_uncompressed_bytes: int = 200_000_000
    max_compression_ratio: float = 200.0


def validate_ooxml_archive(
    content: bytes,
    *,
    document_label: str,
    required_member: str,
    policy: ArchiveSafetyPolicy | None = None,
) -> None:
    """Reject malformed, encrypted, or unexpectedly expansive OOXML archives."""

    active_policy = policy or ArchiveSafetyPolicy()
    if not content:
        raise ValueError(f"invalid {document_label}: file is empty")
    if len(content) > active_policy.max_archive_bytes:
        raise ValueError(
            f"invalid {document_label}: compressed file exceeds "
            f"{active_policy.max_archive_bytes} bytes"
        )

    try:
        with ZipFile(BytesIO(content)) as archive:
            members = archive.infolist()
            names = {member.filename for member in members}
            if required_member not in names:
                raise ValueError(
                    f"invalid {document_label}: required member {required_member!r} is missing"
                )
            if len(members) > active_policy.max_entries:
                raise ValueError(f"invalid {document_label}: archive contains too many entries")

            total_uncompressed = 0
            total_compressed = 0
            for member in members:
                if member.flag_bits & 0x1:
                    raise ValueError(f"invalid {document_label}: encrypted entries are unsupported")
                total_uncompressed += member.file_size
                total_compressed += member.compress_size
                if total_uncompressed > active_policy.max_uncompressed_bytes:
                    raise ValueError(
                        f"invalid {document_label}: expanded archive exceeds safety limit"
                    )

            if total_uncompressed and (
                total_compressed == 0
                or total_uncompressed / total_compressed > active_policy.max_compression_ratio
            ):
                raise ValueError(
                    f"invalid {document_label}: archive compression ratio exceeds safety limit"
                )
    except BadZipFile as error:
        raise ValueError(f"invalid {document_label}: malformed OOXML archive") from error
