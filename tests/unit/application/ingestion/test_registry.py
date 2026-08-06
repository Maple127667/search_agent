import pytest

from search_agent.application.ingestion import ExtractorRegistry, UnsupportedSourceError

from .fakes import TextExtractor


def test_registry_selects_first_supporting_extractor() -> None:
    extractor = TextExtractor()
    assert ExtractorRegistry((extractor,)).select("text/plain", "file:///note.txt") is extractor


def test_registry_rejects_duplicate_ids_and_unsupported_sources() -> None:
    with pytest.raises(ValueError, match="unique"):
        ExtractorRegistry((TextExtractor(), TextExtractor()))

    with pytest.raises(UnsupportedSourceError, match="no extractor"):
        ExtractorRegistry(()).select("application/pdf", "file:///guide.pdf")

