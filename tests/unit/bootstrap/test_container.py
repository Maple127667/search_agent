import asyncio
from pathlib import Path

from search_agent.application.indexing import BuildIndex, IndexBuildStatus
from search_agent.application.ingestion import IngestionStatus, IngestSource
from search_agent.bootstrap import (
    AppSettings,
    FeatureSettings,
    ModelSettings,
    StorageSettings,
    build_container,
)
from search_agent.domain import SourceKind


def test_container_runs_local_ingestion_and_sparse_index_without_model_calls(
    tmp_path: Path,
) -> None:
    settings = AppSettings(
        StorageSettings(str(tmp_path / "knowledge.sqlite")),
        ModelSettings("https://models.example/v1", "secret"),
        FeatureSettings(semantic=False, graph=False, rerank=False),
    )

    with build_container(settings) as container:
        ingested = asyncio.run(
            container.ingestion.ingest(
                IngestSource(
                    "file:///examples/recovery.md",
                    "Example recovery guide",
                    "text/markdown",
                    SourceKind.FILE,
                    b"# Recovery\n\nKeep two verified backups.",
                )
            )
        )
        indexed = asyncio.run(
            container.indexing.build(BuildIndex((ingested.revision,), build_vector=False))
        )

        assert ingested.status is IngestionStatus.CREATED
        assert indexed.status is IndexBuildStatus.BUILT
        assert indexed.node_count == 2
        assert not indexed.vectorized
        assert container.graph is None
