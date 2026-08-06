import pytest

from search_agent.adapters.extraction.decoding import TextDecodingError, decode_text, line_number_at


def test_decodes_utf8_bom_and_counts_lines() -> None:
    text, warnings = decode_text(b"\xef\xbb\xbffirst\nsecond")

    assert text == "first\nsecond"
    assert warnings == ()
    assert line_number_at(text, 6) == 2


def test_decodes_utf16_with_warning_and_rejects_unknown_bytes() -> None:
    text, warnings = decode_text("内容".encode("utf-16"))

    assert text == "内容"
    assert warnings == ("decoded UTF-16 source",)
    with pytest.raises(TextDecodingError, match="valid UTF-8"):
        decode_text(b"\x80")

