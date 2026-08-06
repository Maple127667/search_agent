"""Built-in extractors for dependency-free source formats."""

from .json_document import JsonExtractor
from .markdown import MarkdownExtractor
from .plain_text import PlainTextExtractor

__all__ = ["JsonExtractor", "MarkdownExtractor", "PlainTextExtractor"]

