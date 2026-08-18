"""TOML plus environment configuration with secrets kept out of source files."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from search_agent.adapters.models import StructuredOutputMode


class ConfigurationError(ValueError):
    """Raised when startup configuration is missing or malformed."""


@dataclass(frozen=True, slots=True)
class StorageSettings:
    database_path: str = "data/search-agent.sqlite"

    def __post_init__(self) -> None:
        if not self.database_path.strip():
            raise ConfigurationError("storage.database_path must not be blank")


@dataclass(frozen=True, slots=True)
class ModelSettings:
    base_url: str
    api_key: str = field(repr=False)
    answer_model: str = "chat-fast"
    rerank_model: str = "chat-fast"
    entity_model: str = "reasoner"
    embedding_model: str = "ali-text-embedding-v4"
    embedding_dimensions: int = 1_024
    embedding_send_dimensions: bool = True
    embedding_batch_size: int = 64
    structured_output: StructuredOutputMode = StructuredOutputMode.JSON_OBJECT
    timeout_seconds: float = 30.0
    answer_max_output_tokens: int = 8_192
    answer_max_repair_attempts: int = 1

    def __post_init__(self) -> None:
        for field_name in (
            "base_url",
            "api_key",
            "answer_model",
            "rerank_model",
            "entity_model",
            "embedding_model",
        ):
            if not getattr(self, field_name).strip():
                raise ConfigurationError(f"models.{field_name} must not be blank")
        if self.embedding_dimensions < 1:
            raise ConfigurationError("models.embedding_dimensions must be positive")
        if self.embedding_batch_size < 1:
            raise ConfigurationError("models.embedding_batch_size must be positive")
        if self.timeout_seconds <= 0:
            raise ConfigurationError("models.timeout_seconds must be positive")
        if self.answer_max_output_tokens < 1:
            raise ConfigurationError("models.answer_max_output_tokens must be positive")
        if self.answer_max_repair_attempts < 0:
            raise ConfigurationError(
                "models.answer_max_repair_attempts must be non-negative"
            )


@dataclass(frozen=True, slots=True)
class FeatureSettings:
    semantic: bool = True
    structural: bool = True
    memory: bool = True
    graph: bool = True
    rerank: bool = True


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    per_route_limit: int = 24
    final_limit: int = 10
    max_latency_ms: int = 2_000
    evidence_max_per_source: int = 3
    fusion_rrf_k: int = 60
    fusion_structural_weight: float = 0.8
    query_expansion: bool = False
    intent_classification: bool = False
    intent_timeout_ms: int = 2_000
    rerank_retrieval_weight: float = 0.3
    rerank_timeout_ms: int = 10_000
    document_reading: bool = False
    document_token_budget: int = 12_000
    document_max_documents: int = 4
    document_judge_timeout_ms: int = 10_000

    def __post_init__(self) -> None:
        if min(self.per_route_limit, self.final_limit, self.max_latency_ms) < 1:
            raise ConfigurationError("retrieval limits and latency must be positive")
        if self.evidence_max_per_source < 1:
            raise ConfigurationError("evidence_max_per_source must be positive")
        if self.fusion_rrf_k < 1:
            raise ConfigurationError("fusion_rrf_k must be positive")
        if self.fusion_structural_weight <= 0:
            raise ConfigurationError("fusion_structural_weight must be positive")
        if not 0.0 <= self.rerank_retrieval_weight <= 1.0:
            raise ConfigurationError("rerank_retrieval_weight must be between 0 and 1")
        if self.rerank_timeout_ms < 1:
            raise ConfigurationError("rerank_timeout_ms must be positive")
        if self.intent_timeout_ms < 1:
            raise ConfigurationError("intent_timeout_ms must be positive")
        if self.document_token_budget < 1_000:
            raise ConfigurationError("document_token_budget must be at least 1000")
        if self.document_max_documents < 1:
            raise ConfigurationError("document_max_documents must be positive")
        if self.document_judge_timeout_ms < 1:
            raise ConfigurationError("document_judge_timeout_ms must be positive")


@dataclass(frozen=True, slots=True)
class SegmentationSettings:
    jieba_dict_path: str = ""

    def __post_init__(self) -> None:
        # Empty string is valid (means no custom dict); non-empty must be a path
        pass


@dataclass(frozen=True, slots=True)
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 8787
    api_token: str = field(default="", repr=False)
    max_body_bytes: int = 32_000_000

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ConfigurationError("server.host must not be blank")
        if not 1 <= self.port <= 65_535:
            raise ConfigurationError("server.port must be within [1, 65535]")
        if self.max_body_bytes < 1:
            raise ConfigurationError("server.max_body_bytes must be positive")
        local_hosts = {"127.0.0.1", "localhost", "::1"}
        if self.host not in local_hosts and not self.api_token:
            raise ConfigurationError("non-local HTTP binding requires SEARCH_AGENT_HTTP_TOKEN")


@dataclass(frozen=True, slots=True)
class AppSettings:
    storage: StorageSettings
    models: ModelSettings
    features: FeatureSettings = FeatureSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    segmentation: SegmentationSettings = SegmentationSettings()
    server: ServerSettings = ServerSettings()


def load_settings(
    path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
) -> AppSettings:
    environment = os.environ if environ is None else environ
    config_path = Path(path)
    try:
        with config_path.open("rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ConfigurationError(f"could not load configuration: {error}") from error

    storage = _table(raw, "storage")
    models = _table(raw, "models")
    features = _table(raw, "features", required=False)
    retrieval = _table(raw, "retrieval", required=False)
    segmentation_table = _table(raw, "segmentation", required=False)
    server = _table(raw, "server", required=False)
    api_key_env = _string(models, "api_key_env", "SEARCH_AGENT_API_KEY")
    api_key = environment.get("SEARCH_AGENT_API_KEY") or environment.get(api_key_env, "")
    query_expansion_env = _environment_bool(
        environment,
        "SEARCH_AGENT_QUERY_EXPANSION",
        _boolean(retrieval, "query_expansion", False),
    )
    rerank_weight_env = _environment_number(
        environment,
        "SEARCH_AGENT_RERANK_RETRIEVAL_WEIGHT",
        _number(retrieval, "rerank_retrieval_weight", 0.3),
    )
    rerank_timeout_env = _environment_int(
        environment,
        "SEARCH_AGENT_RERANK_TIMEOUT_MS",
        _integer(retrieval, "rerank_timeout_ms", 10_000),
    )
    intent_classification_env = _environment_bool(
        environment,
        "SEARCH_AGENT_INTENT_CLASSIFICATION",
        _boolean(retrieval, "intent_classification", False),
    )
    intent_timeout_env = _environment_int(
        environment,
        "SEARCH_AGENT_INTENT_TIMEOUT_MS",
        _integer(retrieval, "intent_timeout_ms", 2_000),
    )
    document_reading_env = _environment_bool(
        environment,
        "SEARCH_AGENT_DOCUMENT_READING",
        _boolean(retrieval, "document_reading", False),
    )
    document_budget_env = _environment_int(
        environment,
        "SEARCH_AGENT_DOCUMENT_TOKEN_BUDGET",
        _integer(retrieval, "document_token_budget", 12_000),
    )
    document_max_env = _environment_int(
        environment,
        "SEARCH_AGENT_DOCUMENT_MAX_DOCUMENTS",
        _integer(retrieval, "document_max_documents", 4),
    )
    document_judge_timeout_env = _environment_int(
        environment,
        "SEARCH_AGENT_DOCUMENT_JUDGE_TIMEOUT_MS",
        _integer(retrieval, "document_judge_timeout_ms", 10_000),
    )
    return AppSettings(
        storage=StorageSettings(
            environment.get(
                "SEARCH_AGENT_DATABASE_PATH",
                _string(storage, "database_path", "data/search-agent.sqlite"),
            )
        ),
        models=ModelSettings(
            base_url=environment.get(
                "SEARCH_AGENT_MODEL_BASE_URL", _string(models, "base_url", "")
            ),
            api_key=api_key,
            answer_model=environment.get(
                "SEARCH_AGENT_ANSWER_MODEL", _string(models, "answer_model", "chat-fast")
            ),
            rerank_model=environment.get(
                "SEARCH_AGENT_RERANK_MODEL", _string(models, "rerank_model", "chat-fast")
            ),
            entity_model=environment.get(
                "SEARCH_AGENT_ENTITY_MODEL", _string(models, "entity_model", "reasoner")
            ),
            embedding_model=environment.get(
                "SEARCH_AGENT_EMBEDDING_MODEL",
                _string(models, "embedding_model", "ali-text-embedding-v4"),
            ),
            embedding_dimensions=_environment_int(
                environment,
                "SEARCH_AGENT_EMBEDDING_DIMENSIONS",
                _integer(models, "embedding_dimensions", 1_024),
            ),
            embedding_send_dimensions=_environment_bool(
                environment,
                "SEARCH_AGENT_EMBEDDING_SEND_DIMENSIONS",
                _boolean(models, "embedding_send_dimensions", True),
            ),
            embedding_batch_size=_environment_int(
                environment,
                "SEARCH_AGENT_EMBEDDING_BATCH_SIZE",
                _integer(models, "embedding_batch_size", 64),
            ),
            structured_output=_structured_mode(
                environment.get(
                    "SEARCH_AGENT_STRUCTURED_OUTPUT",
                    _string(models, "structured_output", "json_object"),
                )
            ),
            timeout_seconds=_number(models, "timeout_seconds", 30.0),
            answer_max_output_tokens=_environment_int(
                environment,
                "SEARCH_AGENT_ANSWER_MAX_OUTPUT_TOKENS",
                _integer(models, "answer_max_output_tokens", 8_192),
            ),
            answer_max_repair_attempts=_environment_int(
                environment,
                "SEARCH_AGENT_ANSWER_MAX_REPAIR_ATTEMPTS",
                _integer(models, "answer_max_repair_attempts", 1),
            ),
        ),
        features=FeatureSettings(
            semantic=_boolean(features, "semantic", True),
            structural=_boolean(features, "structural", True),
            memory=_boolean(features, "memory", True),
            graph=_boolean(features, "graph", True),
            rerank=_boolean(features, "rerank", True),
        ),
        retrieval=RetrievalSettings(
            per_route_limit=_integer(retrieval, "per_route_limit", 24),
            final_limit=_integer(retrieval, "final_limit", 10),
            max_latency_ms=_integer(retrieval, "max_latency_ms", 2_000),
            evidence_max_per_source=_integer(retrieval, "evidence_max_per_source", 3),
            fusion_rrf_k=_integer(retrieval, "fusion_rrf_k", 60),
            fusion_structural_weight=_number(retrieval, "fusion_structural_weight", 0.8),
            query_expansion=query_expansion_env,
            intent_classification=intent_classification_env,
            intent_timeout_ms=intent_timeout_env,
            rerank_retrieval_weight=rerank_weight_env,
            rerank_timeout_ms=rerank_timeout_env,
            document_reading=document_reading_env,
            document_token_budget=document_budget_env,
            document_max_documents=document_max_env,
            document_judge_timeout_ms=document_judge_timeout_env,
        ),
        segmentation=SegmentationSettings(
            jieba_dict_path=_string(segmentation_table, "jieba_dict_path", "")
        ),
        server=ServerSettings(
            host=environment.get("SEARCH_AGENT_HTTP_HOST", _string(server, "host", "127.0.0.1")),
            port=_environment_int(
                environment, "SEARCH_AGENT_HTTP_PORT", _integer(server, "port", 8_787)
            ),
            api_token=environment.get("SEARCH_AGENT_HTTP_TOKEN", ""),
            max_body_bytes=_integer(server, "max_body_bytes", 32_000_000),
        ),
    )


def _table(
    value: Mapping[str, object], key: str, *, required: bool = True
) -> Mapping[str, object]:
    result = value.get(key)
    if result is None and not required:
        return {}
    if not isinstance(result, dict):
        raise ConfigurationError(f"{key} must be a TOML table")
    return result


def _string(table: Mapping[str, object], key: str, default: str) -> str:
    value = table.get(key, default)
    if not isinstance(value, str):
        raise ConfigurationError(f"{key} must be a string")
    return value


def _integer(table: Mapping[str, object], key: str, default: int) -> int:
    value = table.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigurationError(f"{key} must be an integer")
    return value


def _number(table: Mapping[str, object], key: str, default: float) -> float:
    value = table.get(key, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigurationError(f"{key} must be a number")
    return float(value)


def _boolean(table: Mapping[str, object], key: str, default: bool) -> bool:
    value = table.get(key, default)
    if not isinstance(value, bool):
        raise ConfigurationError(f"{key} must be a boolean")
    return value


def _environment_int(
    environment: Mapping[str, str], key: str, default: int
) -> int:
    value = environment.get(key)
    try:
        return default if value is None else int(value)
    except ValueError as error:
        raise ConfigurationError(f"{key} must be an integer") from error


def _environment_number(
    environment: Mapping[str, str], key: str, default: float
) -> float:
    value = environment.get(key)
    try:
        return default if value is None else float(value)
    except ValueError as error:
        raise ConfigurationError(f"{key} must be a number") from error


def _environment_bool(
    environment: Mapping[str, str], key: str, default: bool
) -> bool:
    value = environment.get(key)
    if value is None:
        return default
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{key} must be a boolean")


def _structured_mode(value: str) -> StructuredOutputMode:
    try:
        return StructuredOutputMode(value)
    except ValueError as error:
        raise ConfigurationError(f"unsupported structured output mode: {value}") from error
