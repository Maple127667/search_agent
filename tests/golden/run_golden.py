"""Run the frozen golden corpus against a live model gateway.

Golden cases are bound to knowledge nodes at runtime through content sentinels,
so the suite survives checkout path changes (node IDs embed the source URI).
Re-ingesting unchanged corpus bytes stays idempotent; when a source changes,
update cases.json explicitly as required by docs/engineering/quality.md §8.

Usage (from the repository root, with model credentials in the environment):
    python tests/golden/run_golden.py [--config search-agent.toml] [--require-pass]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from search_agent.application.corpus import UpdateCorpus  # noqa: E402
from search_agent.application.ingestion import IngestSource  # noqa: E402
from search_agent.bootstrap import build_container, load_settings  # noqa: E402
from search_agent.domain import SourceKind  # noqa: E402

GOLDEN = Path(__file__).resolve().parent
DATA = ROOT / "data" / "golden"


def load_local_env() -> None:
    """Optional developer convenience: real secrets still only arrive via env vars."""
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


async def ingest_if_needed(container) -> None:
    with container.database.read() as connection:
        active = connection.execute("SELECT COUNT(*) AS c FROM active_snapshot").fetchone()["c"]
    if active:
        print("[golden] active snapshot present, skipping ingestion")
        return
    commands = []
    for path in sorted(p for p in (GOLDEN / "corpus").iterdir() if p.is_file()):
        content = await asyncio.to_thread(path.read_bytes)
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        commands.append(
            IngestSource(path.as_uri(), path.name, media_type, SourceKind.FILE, content)
        )
    result = await container.corpus.update(
        UpdateCorpus(tuple(commands), build_vector=True, activate=True, enqueue_graph=False)
    )
    print(f"[golden] ingested {len(result.ingestions)} sources -> {result.index.status}")


def resolve_suite(container, cases_payload: dict) -> Path:
    with container.database.read() as connection:
        rows = connection.execute("SELECT node_id, text FROM knowledge_nodes").fetchall()
    nodes = [(row["node_id"], row["text"]) for row in rows]
    cases = []
    missing = []
    for index, item in enumerate(cases_payload["facts"], start=1):
        matches = sorted(
            ((nid, text) for nid, text in nodes if item["sentinel"] in text),
            key=lambda pair: len(pair[1]),
        )
        if not matches:
            missing.append(item["sentinel"])
            continue
        cases.append(
            {
                "case_id": f"q{index:02d}",
                "question": item["question"],
                "intent": item["intent"],
                "relevant_node_ids": [matches[0][0]],
                "expected_answer_terms": item["expected_terms"],
                "should_answer": True,
                "latency_budget_ms": 20000.0,
                "tags": [item["doc"].rsplit(".", maxsplit=1)[-1]],
            }
        )
    for index, item in enumerate(cases_payload["unanswerable"], start=1):
        cases.append(
            {
                "case_id": f"u{index:02d}",
                "question": item["question"],
                "intent": "lookup",
                "should_answer": False,
                "latency_budget_ms": 20000.0,
                "tags": item["tags"],
            }
        )
    if missing:
        raise ValueError(f"sentinels not found in knowledge nodes: {missing}")
    DATA.mkdir(parents=True, exist_ok=True)
    suite_path = DATA / "suite.json"
    suite_path.write_text(
        json.dumps({"suite_id": "golden-general-v1", "cases": cases}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[golden] resolved {len(cases)} cases against {len(nodes)} nodes")
    return suite_path


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="search-agent.toml")
    parser.add_argument("--require-pass", action="store_true")
    arguments = parser.parse_args()

    load_local_env()
    os.environ.setdefault(
        "SEARCH_AGENT_DATABASE_PATH", str(DATA / "search-agent.sqlite")
    )
    settings = load_settings(ROOT / arguments.config)
    cases_payload = json.loads((GOLDEN / "cases.json").read_text(encoding="utf-8"))
    with build_container(settings) as container:
        await ingest_if_needed(container)
        suite_path = resolve_suite(container, cases_payload)
        from search_agent.interfaces.cli.evaluation import load_evaluation_suite

        report = await container.evaluation.run(
            load_evaluation_suite(suite_path), container.evaluation_target
        )
    print("[golden] macro metrics:")
    for name, value in report.metrics:
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
    print(f"[golden] gates passed: {report.passed}; failures: {list(report.failures)}")
    (DATA / "golden-report.json").write_text(
        json.dumps(
            {"metrics": dict(report.metrics), "passed": report.passed,
             "failures": list(report.failures)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0 if report.passed or not arguments.require_pass else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
