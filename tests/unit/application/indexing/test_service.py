import asyncio

import pytest

from search_agent.application.indexing import (
    BuildIndex,
    IndexBuildError,
    IndexBuildStatus,
    IndexingService,
    NodeVectorizer,
)
from search_agent.domain import SnapshotState

from .fakes import (
    BuildBarrier,
    ConcurrentIndexStub,
    EmbedderStub,
    FixedClock,
    IndexStub,
    PublicationStub,
    SnapshotCatalogStub,
    SourceCatalogStub,
    make_node,
    make_revision,
)


def make_service(
    *,
    lexical: IndexStub | None = None,
    structural: IndexStub | None = None,
    vector: IndexStub | None = None,
    embedder: EmbedderStub | None = None,
) -> tuple[IndexingService, SnapshotCatalogStub, PublicationStub, EmbedderStub]:
    revision = make_revision()
    sources = SourceCatalogStub({revision.revision_id: (make_node(revision),)})
    snapshots = SnapshotCatalogStub()
    publication = PublicationStub()
    selected_embedder = embedder or EmbedderStub()
    vector_index = vector or IndexStub()
    service = IndexingService(
        sources,
        snapshots,
        publication,
        lexical or IndexStub(),
        structural or IndexStub(),
        FixedClock(),
        vector=vector_index,
        vectorizer=NodeVectorizer(selected_embedder),
    )
    return service, snapshots, publication, selected_embedder


def test_builds_components_in_parallel_then_publishes_ready_snapshot() -> None:
    barrier = BuildBarrier(expected=3)
    service, snapshots, publication, _ = make_service(
        lexical=ConcurrentIndexStub(barrier),
        structural=ConcurrentIndexStub(barrier),
        vector=ConcurrentIndexStub(barrier),
    )

    result = asyncio.run(service.build(BuildIndex((make_revision(),))))

    assert result.status is IndexBuildStatus.BUILT
    assert result.snapshot.state is SnapshotState.READY
    assert result.node_count == 1
    assert result.vectorized is True
    assert publication.active == result.snapshot.snapshot_id
    assert [item.state for item in snapshots.history] == [
        SnapshotState.BUILDING,
        SnapshotState.READY,
    ]


def test_reuses_ready_snapshot_without_rebuilding() -> None:
    lexical = IndexStub()
    structural = IndexStub()
    vector = IndexStub()
    service, _, publication, _ = make_service(
        lexical=lexical, structural=structural, vector=vector
    )
    command = BuildIndex((make_revision(),))
    first = asyncio.run(service.build(command))
    second = asyncio.run(service.build(command))

    assert second.status is IndexBuildStatus.REUSED
    assert second.snapshot.snapshot_id == first.snapshot.snapshot_id
    assert len(lexical.built) == len(structural.built) == len(vector.built) == 1
    assert publication.active == first.snapshot.snapshot_id


def test_failure_rolls_back_all_components_and_never_publishes() -> None:
    lexical = IndexStub()
    structural = IndexStub(error=RuntimeError("structural failed"))
    vector = IndexStub()
    service, snapshots, publication, _ = make_service(
        lexical=lexical, structural=structural, vector=vector
    )

    with pytest.raises(IndexBuildError, match="structural failed"):
        asyncio.run(service.build(BuildIndex((make_revision(),))))

    assert publication.active is None
    assert snapshots.history[-1].state is SnapshotState.FAILED
    assert len(lexical.dropped) == len(structural.dropped) == len(vector.dropped) == 1


def test_vector_build_can_be_disabled_per_snapshot() -> None:
    vector = IndexStub()
    service, _, _, embedder = make_service(vector=vector)

    result = asyncio.run(service.build(BuildIndex((make_revision(),), build_vector=False)))

    assert result.vectorized is False
    assert vector.built == []
    assert embedder.batch_sizes == []


def test_vectorization_failure_marks_snapshot_failed() -> None:
    service, snapshots, publication, _ = make_service(
        embedder=EmbedderStub(wrong_count=True)
    )

    with pytest.raises(IndexBuildError, match="vectors"):
        asyncio.run(service.build(BuildIndex((make_revision(),))))

    assert snapshots.history[-1].state is SnapshotState.FAILED
    assert publication.active is None
