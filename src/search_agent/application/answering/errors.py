"""Answer parsing and validation failures."""


class AnsweringError(Exception):
    """Base class for answering failures."""


class AnswerFormatError(AnsweringError):
    """Raised when model output does not match the claim schema."""

