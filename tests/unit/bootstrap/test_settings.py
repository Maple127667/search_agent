from pathlib import Path

import pytest

from search_agent.adapters.models import StructuredOutputMode
from search_agent.bootstrap import ConfigurationError, ServerSettings, load_settings


def write_config(path: Path, *, base_url: str = "https://models.example/v1") -> None:
    path.write_text(
        f"""
[storage]
database_path = "data/local.sqlite"

[models]
base_url = "{base_url}"
api_key_env = "EXAMPLE_MODEL_KEY"
answer_model = "chat-fast"
embedding_dimensions = 768
embedding_send_dimensions = true
embedding_batch_size = 32
structured_output = "json_schema"

[features]
semantic = false
graph = false

[retrieval]
final_limit = 7
""",
        encoding="utf-8",
    )


def test_loads_toml_and_environment_overrides(tmp_path: Path) -> None:
    path = tmp_path / "search-agent.toml"
    write_config(path)

    settings = load_settings(
        path,
        environ={
            "EXAMPLE_MODEL_KEY": "secret",
            "SEARCH_AGENT_ANSWER_MODEL": "reasoner",
            "SEARCH_AGENT_EMBEDDING_DIMENSIONS": "1024",
            "SEARCH_AGENT_EMBEDDING_SEND_DIMENSIONS": "false",
            "SEARCH_AGENT_EMBEDDING_BATCH_SIZE": "10",
            "SEARCH_AGENT_DATABASE_PATH": str(tmp_path / "override.sqlite"),
        },
    )

    assert settings.models.api_key == "secret"
    assert settings.models.answer_model == "reasoner"
    assert settings.models.embedding_dimensions == 1_024
    assert not settings.models.embedding_send_dimensions
    assert settings.models.embedding_batch_size == 10
    assert settings.models.structured_output is StructuredOutputMode.JSON_SCHEMA
    assert not settings.features.semantic
    assert settings.features.structural
    assert settings.retrieval.final_limit == 7
    assert settings.storage.database_path.endswith("override.sqlite")


def test_rejects_missing_secret_invalid_toml_and_environment(tmp_path: Path) -> None:
    path = tmp_path / "search-agent.toml"
    write_config(path)

    with pytest.raises(ConfigurationError, match="api_key"):
        load_settings(path, environ={})
    with pytest.raises(ConfigurationError, match="must be an integer"):
        load_settings(
            path,
            environ={"EXAMPLE_MODEL_KEY": "secret", "SEARCH_AGENT_EMBEDDING_DIMENSIONS": "x"},
        )
    with pytest.raises(ConfigurationError, match="must be a boolean"):
        load_settings(
            path,
            environ={
                "EXAMPLE_MODEL_KEY": "secret",
                "SEARCH_AGENT_EMBEDDING_SEND_DIMENSIONS": "sometimes",
            },
        )
    path.write_text("not = [valid", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="could not load"):
        load_settings(path, environ={})


def test_non_local_server_requires_token() -> None:
    with pytest.raises(ConfigurationError, match="requires"):
        ServerSettings(host="0.0.0.0")
    assert ServerSettings(host="0.0.0.0", api_token="secret").port == 8787
    assert ServerSettings().max_body_bytes == 32_000_000


def test_secrets_are_not_exposed_by_configuration_repr(tmp_path: Path) -> None:
    path = tmp_path / "search-agent.toml"
    write_config(path)

    settings = load_settings(
        path,
        environ={"EXAMPLE_MODEL_KEY": "model-secret", "SEARCH_AGENT_HTTP_TOKEN": "http-secret"},
    )

    assert "model-secret" not in repr(settings)
    assert "http-secret" not in repr(settings)


def test_answer_max_output_tokens_default_toml_and_environment(tmp_path: Path) -> None:
    path = tmp_path / "search-agent.toml"
    write_config(path)
    settings = load_settings(path, environ={"EXAMPLE_MODEL_KEY": "secret"})
    assert settings.models.answer_max_output_tokens == 8_192

    path.write_text(
        """
[storage]
database_path = "data/local.sqlite"

[models]
base_url = "https://models.example/v1"
api_key_env = "EXAMPLE_MODEL_KEY"
answer_max_output_tokens = 16384
""",
        encoding="utf-8",
    )
    settings = load_settings(path, environ={"EXAMPLE_MODEL_KEY": "secret"})
    assert settings.models.answer_max_output_tokens == 16_384

    settings = load_settings(
        path,
        environ={
            "EXAMPLE_MODEL_KEY": "secret",
            "SEARCH_AGENT_ANSWER_MAX_OUTPUT_TOKENS": "32768",
        },
    )
    assert settings.models.answer_max_output_tokens == 32_768


def test_answer_max_repair_attempts_default_toml_and_environment(tmp_path: Path) -> None:
    path = tmp_path / "search-agent.toml"
    write_config(path)
    settings = load_settings(path, environ={"EXAMPLE_MODEL_KEY": "secret"})
    assert settings.models.answer_max_repair_attempts == 1

    path.write_text(
        """
[storage]
database_path = "data/local.sqlite"

[models]
base_url = "https://models.example/v1"
api_key_env = "EXAMPLE_MODEL_KEY"
answer_max_repair_attempts = 2
""",
        encoding="utf-8",
    )
    settings = load_settings(path, environ={"EXAMPLE_MODEL_KEY": "secret"})
    assert settings.models.answer_max_repair_attempts == 2

    settings = load_settings(
        path,
        environ={
            "EXAMPLE_MODEL_KEY": "secret",
            "SEARCH_AGENT_ANSWER_MAX_REPAIR_ATTEMPTS": "3",
        },
    )
    assert settings.models.answer_max_repair_attempts == 3


def test_answer_max_repair_attempts_must_be_non_negative(tmp_path: Path) -> None:
    path = tmp_path / "search-agent.toml"
    path.write_text(
        """
[storage]
database_path = "data/local.sqlite"

[models]
base_url = "https://models.example/v1"
api_key_env = "EXAMPLE_MODEL_KEY"
answer_max_repair_attempts = -1
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="answer_max_repair_attempts"):
        load_settings(path, environ={"EXAMPLE_MODEL_KEY": "secret"})


def test_answer_max_output_tokens_must_be_positive(tmp_path: Path) -> None:
    path = tmp_path / "search-agent.toml"
    path.write_text(
        """
[storage]
database_path = "data/local.sqlite"

[models]
base_url = "https://models.example/v1"
api_key_env = "EXAMPLE_MODEL_KEY"
answer_max_output_tokens = 0
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="answer_max_output_tokens"):
        load_settings(path, environ={"EXAMPLE_MODEL_KEY": "secret"})
