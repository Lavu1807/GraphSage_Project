class GraphSageError(Exception):
    """Base exception for all GraphSage errors."""

    pass


class ConfigurationError(GraphSageError):
    pass


class DocumentLoadingError(GraphSageError):
    pass


class ChunkingError(GraphSageError):
    pass


class EmbeddingError(GraphSageError):
    pass


class VectorStoreError(GraphSageError):
    pass


class FAISSError(VectorStoreError):
    pass


class ChromaError(VectorStoreError):
    pass


class GraphConnectionError(GraphSageError):
    pass


class GraphTraversalError(GraphSageError):
    pass


class EntityExtractionError(GraphSageError):
    pass


class RelationshipExtractionError(GraphSageError):
    pass


class QueryExpansionError(GraphSageError):
    pass


class RetrievalError(GraphSageError):
    pass


class RerankingError(GraphSageError):
    pass


class PromptBuilderError(GraphSageError):
    pass


class LLMGenerationError(GraphSageError):
    pass


class VerificationError(GraphSageError):
    pass


class ConfidenceEngineError(GraphSageError):
    pass


class FeedbackError(GraphSageError):
    pass
