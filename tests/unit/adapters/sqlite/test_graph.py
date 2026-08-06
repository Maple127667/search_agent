import asyncio

from search_agent.adapters.sqlite import (
    SqliteDatabase,
    SqliteEntityProjectionStore,
    SqliteGraphStore,
)
from search_agent.ports import (
    EntityProjection,
    EntityProjectionStorePort,
    ExtractedEntity,
    GraphEdge,
    GraphStorePort,
)


def projection(node_id: str, digest: str = "aa") -> EntityProjection:
    return EntityProjection(
        node_id,
        digest,
        (ExtractedEntity("Example Service", "system", 0.9),),
        "entity-v1",
    )


def test_projection_cache_round_trips_updates_and_prunes() -> None:
    with SqliteDatabase() as database:
        store = SqliteEntityProjectionStore(database)
        first = projection("node-a")
        second = projection("node-b")

        assert isinstance(store, EntityProjectionStorePort)
        assert asyncio.run(store.get_many(())) == ()
        asyncio.run(store.upsert_many((first, second)))
        assert asyncio.run(store.get_many(("node-b", "missing", "node-a"))) == (second, first)

        updated = projection("node-a", "bb")
        asyncio.run(store.upsert_many((updated,)))
        assert asyncio.run(store.get_many(("node-a",))) == (updated,)
        assert asyncio.run(store.prune_except(("node-a",))) == 1
        assert asyncio.run(store.prune_except(())) == 1


def test_graph_snapshot_replacement_and_bidirectional_neighbors() -> None:
    with SqliteDatabase() as database:
        store = SqliteGraphStore(database)
        edges = (
            GraphEdge("node-a", "node-b", "shared:service", 0.9, ("evidence-1",)),
            GraphEdge("node-c", "node-a", "depends_on", 0.8),
            GraphEdge("node-x", "node-y", "outside", 1.0),
        )

        assert isinstance(store, GraphStorePort)
        asyncio.run(store.replace_snapshot("snapshot-1", edges))
        assert asyncio.run(store.neighbors("snapshot-1", ("node-a",), 5)) == edges[:2]
        assert asyncio.run(store.neighbors("snapshot-1", (), 5)) == ()

        replacement = (GraphEdge("node-a", "node-d", "new", 0.7),)
        asyncio.run(store.replace_snapshot("snapshot-1", replacement))
        assert asyncio.run(store.neighbors("snapshot-1", ("node-a",), 5)) == replacement
        asyncio.run(store.drop_snapshot("snapshot-1"))
        assert asyncio.run(store.neighbors("snapshot-1", ("node-a",), 5)) == ()
