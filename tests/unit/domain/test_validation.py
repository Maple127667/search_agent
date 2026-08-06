from search_agent.domain import freeze_metadata, stable_id


def test_stable_id_is_deterministic_and_separator_safe() -> None:
    assert stable_id("Node", "a", "bc") == stable_id("node", "a", "bc")
    assert stable_id("node", "a", "bc") != stable_id("node", "ab", "c")


def test_freeze_metadata_sorts_and_overwrites_duplicate_keys() -> None:
    metadata = freeze_metadata((('b', '1'), ('a', 'first'), ('a', 'last')))
    assert metadata == (("a", "last"), ("b", "1"))

