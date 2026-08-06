from search_agent import __version__


def test_package_exposes_v4_development_version() -> None:
    assert __version__.startswith("4.")

