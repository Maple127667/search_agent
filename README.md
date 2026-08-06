# Search Agent V4

Search Agent V4 is a greenfield, evidence-first knowledge retrieval system. It is built as a
modular monolith: domain rules stay independent from storage and model vendors, while optional
capabilities such as vector search, memory, and cold graph enrichment are connected through ports.

The implementation follows three priorities:

1. answer correctness and source traceability;
2. predictable retrieval latency;
3. replaceable infrastructure with explicit module boundaries.

The target module map is available in
[`docs/architecture/search-agent-v4-project-structure.svg`](docs/architecture/search-agent-v4-project-structure.svg).

## Development

```powershell
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
mypy src
```

Every capability is committed with its tests. Application modules may depend on domain objects and
ports; adapters implement ports; only the bootstrap package may choose concrete implementations.

