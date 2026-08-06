from datetime import UTC, datetime

from search_agent.ports import ClockPort, ExtractorPort, SnapshotPublicationPort


class FixedClock:
    def now(self) -> datetime:
        return datetime(2026, 1, 1, tzinfo=UTC)


class PublicationStub:
    def __init__(self) -> None:
        self.snapshot_id: str | None = None

    async def publish(self, snapshot_id: str) -> None:
        self.snapshot_id = snapshot_id

    async def active_snapshot_id(self) -> str | None:
        return self.snapshot_id


class IncompleteExtractor:
    @property
    def extractor_id(self) -> str:
        return "incomplete"


def test_runtime_checkable_protocol_accepts_structural_implementation() -> None:
    assert isinstance(FixedClock(), ClockPort)
    assert isinstance(PublicationStub(), SnapshotPublicationPort)


def test_runtime_checkable_protocol_rejects_missing_methods() -> None:
    assert not isinstance(IncompleteExtractor(), ExtractorPort)

