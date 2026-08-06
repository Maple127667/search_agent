"""Conservative text decoding shared by built-in extractors."""

from __future__ import annotations


class TextDecodingError(ValueError):
    """Raised when bytes cannot be decoded without silently losing content."""


def decode_text(content: bytes) -> tuple[str, tuple[str, ...]]:
    """Decode common Unicode encodings and report non-default choices."""

    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16"), ("decoded UTF-16 source",)
    try:
        return content.decode("utf-8-sig"), ()
    except UnicodeDecodeError as error:
        raise TextDecodingError("source is not valid UTF-8 or BOM-marked UTF-16") from error


def line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1

