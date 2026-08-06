from search_agent.domain import Source, SourceKind


def make_source(
    *, uri: str = "file:///examples/handbook.txt", media_type: str = "text/plain"
) -> Source:
    return Source("source-1", uri, SourceKind.FILE, "Example handbook", media_type)

