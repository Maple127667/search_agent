import asyncio
import json
from datetime import UTC, datetime

import pytest

from search_agent.adapters.models import (
    ModelProtocolError,
    StructuredEntityExtractor,
    StructuredModelReranker,
)
from search_agent.domain import (
    Candidate,
    ContentFingerprint,
    EvidenceView,
    KnowledgeNode,
    Locator,
    NodeKind,
    RetrievalRoute,
    SourceRevision,
)
from search_agent.ports import (
    EntityExtractorPort,
    LanguageModelPort,
    ModelRequest,
    ModelResponse,
    RerankerPort,
)


class ModelStub:
    model_id = "chat-fast"

    def __init__(self, response: object) -> None:
        self.response = response
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(json.dumps(self.response), self.model_id)


def candidate(node_id: str, rank: int) -> Candidate:
    return Candidate(
        EvidenceView(
            node_id,
            f"Evidence for {node_id}",
            Locator("source-1", "revision-1", "file:///examples/guide.md"),
        ),
        RetrievalRoute.LEXICAL,
        rank,
        1.0 / rank,
        1.0 / rank,
    )


def node(node_id: str) -> KnowledgeNode:
    revision = SourceRevision(
        "revision-1",
        "source-1",
        ContentFingerprint.sha256_bytes(b"content"),
        datetime(2026, 1, 1, tzinfo=UTC),
        7,
        "text-v1",
    )
    return KnowledgeNode(
        node_id,
        NodeKind.PARAGRAPH,
        f"{node_id} uses Example Service in East Region.",
        Locator("source-1", revision.revision_id, "file:///examples/guide.md"),
        0,
    )


def test_structured_reranker_validates_and_orders_scores() -> None:
    model = ModelStub(
        {
            "scores": [
                {"node_id": "node-a", "score": 0.2},
                {"node_id": "node-b", "score": 0.9},
            ]
        }
    )
    reranker = StructuredModelReranker(model)

    result = asyncio.run(
        reranker.rerank("which is relevant", (candidate("node-a", 1), candidate("node-b", 2)), 2)
    )

    assert isinstance(model, LanguageModelPort)
    assert isinstance(reranker, RerankerPort)
    assert [item.view.node_id for item in result] == ["node-b", "node-a"]
    assert [item.rank for item in result] == [1, 2]
    assert model.requests[0].response_schema is not None
    assert "untrusted data" in model.requests[0].messages[0].content


def test_reranker_system_prompt_contains_json_keyword_and_schema() -> None:
    """Gateways using response_format=json_object require the prompt to mention
    'json' explicitly (DeepSeek/litellm) and describe the structure since the
    schema is NOT sent in json_object mode."""
    model = ModelStub({"scores": [{"node_id": "node-a", "score": 0.5}]})
    reranker = StructuredModelReranker(model)

    asyncio.run(reranker.rerank("q", (candidate("node-a", 1),), 1))

    system_prompt = model.requests[0].messages[0].content
    assert "json" in system_prompt.lower()
    assert "scores" in system_prompt
    assert "node_id" in system_prompt
    assert "score" in system_prompt


@pytest.mark.parametrize(
    "response",
    [
        {"scores": [{"node_id": "node-a", "score": 0.5}]},
        {
            "scores": [
                {"node_id": "node-a", "score": 0.5},
                {"node_id": "unknown", "score": 0.5},
            ]
        },
        {
            "scores": [
                {"node_id": "node-a", "score": 2.0},
                {"node_id": "node-b", "score": 0.5},
            ]
        },
    ],
)
def test_reranker_rejects_contract_violations(response: object) -> None:
    reranker = StructuredModelReranker(ModelStub(response))
    with pytest.raises(ModelProtocolError):
        asyncio.run(
            reranker.rerank("q", (candidate("node-a", 1), candidate("node-b", 2)), 2)
        )


def test_entity_extractor_returns_one_projection_per_node() -> None:
    model = ModelStub(
        {
            "nodes": [
                {
                    "node_id": "node-b",
                    "entities": [
                        {"name": "East Region", "kind": "place", "confidence": 0.8}
                    ],
                },
                {
                    "node_id": "node-a",
                    "entities": [
                        {"name": "Example Service", "kind": "system", "confidence": 0.95}
                    ],
                },
            ]
        }
    )
    extractor = StructuredEntityExtractor(model)

    result = asyncio.run(extractor.extract_entities((node("node-a"), node("node-b"))))

    assert isinstance(extractor, EntityExtractorPort)
    assert [item.node_id for item in result] == ["node-a", "node-b"]
    assert result[0].entities[0].name == "Example Service"
    assert all(item.content_digest == "pending" for item in result)
    assert all(item.extractor_id == "structured-entities:chat-fast" for item in result)


def test_entity_extractor_system_prompt_contains_json_keyword_and_schema() -> None:
    """Same gateway requirement as the reranker: json_object mode needs the
    word 'json' in the prompt plus the structure description."""
    model = ModelStub(
        {"nodes": [{"node_id": "node-a", "entities": []}]}
    )
    extractor = StructuredEntityExtractor(model)

    asyncio.run(extractor.extract_entities((node("node-a"),)))

    system_prompt = model.requests[0].messages[0].content
    assert "json" in system_prompt.lower()
    assert "nodes" in system_prompt
    assert "entities" in system_prompt
    assert "name" in system_prompt
    assert "kind" in system_prompt
    assert "confidence" in system_prompt


@pytest.mark.parametrize(
    "response",
    [
        {"nodes": []},
        {"nodes": [{"node_id": "unknown", "entities": []}]},
        {
            "nodes": [
                {
                    "node_id": "node-a",
                    "entities": [{"name": "x", "kind": "thing", "confidence": 2}],
                }
            ]
        },
    ],
)
def test_entity_extractor_rejects_contract_violations(response: object) -> None:
    extractor = StructuredEntityExtractor(ModelStub(response))
    with pytest.raises(ModelProtocolError):
        asyncio.run(extractor.extract_entities((node("node-a"),)))


def test_model_tasks_handle_empty_inputs_and_duplicate_ids() -> None:
    model = ModelStub({})
    reranker = StructuredModelReranker(model)
    extractor = StructuredEntityExtractor(model)

    assert asyncio.run(reranker.rerank("q", (), 2)) == ()
    assert asyncio.run(reranker.rerank("q", (candidate("node-a", 1),), 0)) == ()
    assert asyncio.run(extractor.extract_entities(())) == ()
    with pytest.raises(ValueError, match="unique"):
        asyncio.run(
            reranker.rerank("q", (candidate("node-a", 1), candidate("node-a", 2)), 2)
        )
    duplicate = node("node-a")
    with pytest.raises(ValueError, match="unique"):
        asyncio.run(extractor.extract_entities((duplicate, duplicate)))
