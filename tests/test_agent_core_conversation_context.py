from search_agent.agent_core.conversation_context import (
    context_has_citations,
    contextualize_question,
    contextualized_retrieval_question,
    history_context,
    looks_like_question_or_file_request,
)


def test_history_context_keeps_recent_messages_and_dedupes_recent_citations() -> None:
    history = [{"role": "user", "content": f"old {index}"} for index in range(4)]
    history.extend(
        [
            {
                "role": "assistant",
                "content": "answer one",
                "result": {
                    "citations": [
                        {"source_path": "a.md", "span": "L1", "evidence_type": "doc", "summary": "old summary"},
                        {"source_path": "b.md", "span": "L2", "evidence_type": "doc", "summary": "summary b"},
                    ]
                },
            },
            {"role": "user", "content": "current user"},
            {
                "role": "assistant",
                "content": "latest answer",
                "result": {
                    "citations": [
                        {"source_path": "a.md", "span": "L1", "evidence_type": "doc", "summary": "new summary"},
                        {"source_path": "c.md", "span": "L3", "evidence_type": "config", "summary": "summary c"},
                    ]
                },
            },
        ]
    )

    context = history_context(history)

    assert context["last_user"] == "current user"
    assert context["last_answer"] == "latest answer"
    assert len(context["messages"]) <= 8
    assert context["citations"] == [
        {"source_path": "b.md", "span": "L2", "evidence_type": "doc", "summary": "summary b"},
        {"source_path": "a.md", "span": "L1", "evidence_type": "doc", "summary": "new summary"},
        {"source_path": "c.md", "span": "L3", "evidence_type": "config", "summary": "summary c"},
    ]


def test_context_prompts_preserve_current_instruction_priority() -> None:
    context = history_context(
        [
            {"role": "user", "content": "explain alpha"},
            {
                "role": "assistant",
                "content": "alpha is in a.md",
                "result": {"citations": [{"source_path": "a.md", "span": "L1", "evidence_type": "doc", "summary": "alpha"}]},
            },
        ]
    )

    full_prompt = contextualize_question("where is it defined?", context)
    retrieval_query = contextualized_retrieval_question("where is it defined?", context)

    assert "where is it defined?" in full_prompt
    assert "a.md L1 [doc]" in full_prompt
    assert retrieval_query.startswith("where is it defined?")
    assert "Current user request" not in retrieval_query
    assert "current request remains authoritative" not in retrieval_query
    assert "a.md L1 alpha" in retrieval_query


def test_context_question_detection_helpers() -> None:
    assert context_has_citations({"citations": [{"source_path": "a.md"}]}) is True
    assert context_has_citations({"citations": []}) is False
    assert looks_like_question_or_file_request("Where is it defined exactly?") is True
    assert looks_like_question_or_file_request("continue explaining this file") is True
    assert looks_like_question_or_file_request("thanks, got it") is False


def test_contextualized_retrieval_query_carries_prior_dense_header_without_prompt_noise() -> None:
    context = history_context(
        [
            {"role": "user", "content": "Explain the inference headers."},
            {
                "role": "assistant",
                "content": "The answer mentions Eigen/Dense in inference_node.hpp and robot_interface.hpp.",
                "result": {
                    "answer": "The code includes <Eigen/Dense> from inference_node.hpp and uses Eigen::VectorXf in ModelContext.",
                    "citations": [
                        {
                            "source_path": "roboto_origin/modules/atom01_deploy/src/inference/src/inference_node.hpp",
                            "span": "L1-L80",
                            "evidence_type": "runtime_code",
                            "summary": "#include <Eigen/Dense>",
                        }
                    ],
                    "hits": [
                        {
                            "source_path": "roboto_origin/modules/atom01_deploy/src/inference/src/inference_node.hpp",
                            "span": "file_mirror",
                            "summary": "InferenceNode header includes Eigen/Dense",
                        }
                    ],
                },
            },
        ]
    )

    query = contextualized_retrieval_question("Where is that Dense header used?", context)

    assert "Where is that Dense header used?" in query
    assert "Eigen/Dense" in query
    assert "inference_node.hpp" in query
    assert "Current user request" not in query
    assert "following context" not in query
