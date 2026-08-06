"""Provider-neutral model adapters built on OpenAI-compatible HTTP endpoints."""

from .errors import ModelProtocolError, ModelTransportError
from .openai_chat import ChatModelConfig, OpenAICompatibleChatModel, StructuredOutputMode
from .openai_embeddings import EmbeddingModelConfig, OpenAICompatibleEmbedder
from .tasks import StructuredEntityExtractor, StructuredModelReranker
from .transport import JsonTransport, TransportConfig, UrllibJsonTransport

__all__ = [
    "ChatModelConfig",
    "EmbeddingModelConfig",
    "JsonTransport",
    "ModelProtocolError",
    "ModelTransportError",
    "OpenAICompatibleChatModel",
    "OpenAICompatibleEmbedder",
    "StructuredEntityExtractor",
    "StructuredModelReranker",
    "StructuredOutputMode",
    "TransportConfig",
    "UrllibJsonTransport",
]
