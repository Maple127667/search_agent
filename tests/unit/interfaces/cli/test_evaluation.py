import json
from pathlib import Path

import pytest

from search_agent.domain import QueryIntent
from search_agent.interfaces.cli.evaluation import load_evaluation_suite


def test_loads_version_controlled_evaluation_suite(tmp_path: Path) -> None:
    path = tmp_path / "gold.json"
    path.write_text(
        json.dumps(
            {
                "suite_id": "manuals-v1",
                "cases": [
                    {
                        "case_id": "cooling-first-check",
                        "question": "What should be checked first?",
                        "intent": "lookup",
                        "history": ["The device is overheating"],
                        "relevant_node_ids": ["node-1"],
                        "expected_answer_terms": ["air intake"],
                        "tags": ["exact-fact"],
                    },
                    {
                        "case_id": "unknown-warranty",
                        "question": "What is the warranty?",
                        "relevant_node_ids": [],
                        "should_answer": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    suite = load_evaluation_suite(path)

    assert suite.suite_id == "manuals-v1"
    assert len(suite.cases) == 2
    assert suite.cases[0].query.intent is QueryIntent.LOOKUP
    assert suite.cases[0].query.conversation_turns == ("The device is overheating",)
    assert not suite.cases[1].should_answer


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"suite_id": "x", "cases": "bad"},
        {"suite_id": "x", "cases": [{"case_id": "x", "question": "q"}]},
    ],
)
def test_rejects_malformed_evaluation_suites(tmp_path: Path, payload: object) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises((TypeError, ValueError)):
        load_evaluation_suite(path)
