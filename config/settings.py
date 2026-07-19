import os

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from config.defaults import *
from config.validators import validate_positive, validate_probability
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingSettings(BaseSettings):
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_dimension: int = Field(default=384)
    batch_size: int = Field(default=32)
    normalize_embeddings: bool = Field(default=True)

    @field_validator("batch_size")
    @classmethod
    def check_batch_size(cls, v):
        return validate_positive(v)


class RetrievalSettings(BaseSettings):
    top_k: int = Field(default=5)
    similarity_threshold: float = Field(default=0.5)
    rerank_top_k: int = Field(default=5)
    max_context_chunks: int = Field(default=20)
    graph_depth: int = Field(default=2)

    @field_validator("top_k", "rerank_top_k", "graph_depth", "max_context_chunks")
    @classmethod
    def check_positive(cls, v):
        return validate_positive(v)

    @field_validator("similarity_threshold")
    @classmethod
    def check_prob(cls, v):
        return validate_probability(v)


class LLMSettings(BaseSettings):
    provider: str = Field(default=DEFAULT_LLM_PROVIDER)
    model_name: str = Field(default=DEFAULT_LLM_MODEL)
    temperature: float = Field(default=0.7)
    max_tokens: int = Field(default=2000)
    timeout: int = Field(default=60)
    openai_api_key: str = Field(default="")
    gemini_api_key: str = Field(default="")
    ollama_host: str = Field(default=DEFAULT_OLLAMA_HOST)

    @field_validator("timeout", "max_tokens")
    @classmethod
    def check_positive(cls, v):
        return validate_positive(v)


class VectorStoreSettings(BaseSettings):
    chroma_directory: str = Field(default=CHROMA_DB_DIR)
    faiss_directory: str = Field(default=FAISS_INDEX_DIR)
    collection_name: str = Field(default="graphsage_collection")


class Neo4jSettings(BaseSettings):
    uri: str = Field(default=DEFAULT_NEO4J_URI)
    username: str = Field(default="neo4j")
    password: str = Field(default="password")
    database: str = Field(default="neo4j")


class EvaluationSettings(BaseSettings):
    confidence_threshold: float = Field(default=60.0)
    verification_threshold: float = Field(default=0.8)
    max_retry_attempts: int = Field(default=3)

    @field_validator("max_retry_attempts")
    @classmethod
    def check_positive(cls, v):
        return validate_positive(v)


class FeedbackSettings(BaseSettings):
    feedback_directory: str = Field(default=FEEDBACK_DIR)
    analytics_directory: str = Field(default=os.path.join(FEEDBACK_DIR, "analytics"))


class LoggingSettings(BaseSettings):
    log_level: str = Field(default="INFO")
    log_directory: str = Field(default=LOGS_DIR)
    enable_console_logging: bool = Field(default=True)
    enable_file_logging: bool = Field(default=True)


class AppSettings(BaseSettings):
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    neo4j: Neo4jSettings = Field(default_factory=Neo4jSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    feedback: FeedbackSettings = Field(default_factory=FeedbackSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    upload_dir: str = Field(default=UPLOAD_DIR)
    processed_dir: str = Field(default=PROCESSED_DIR)
    metadata_dir: str = Field(default=METADATA_DIR)
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)
    supported_extensions: list[str] = Field(default_factory=lambda: SUPPORTED_EXTENSIONS)

    vector_weight: float = Field(default=0.7)
    graph_weight: float = Field(default=0.3)
    adaptive_retrieval_enabled: bool = Field(default=True)
    adaptive_retrieval_configs: dict = Field(
        default_factory=lambda: {
            "Definition": {"top_k": 5, "graph_depth": 1},
            "Fact Lookup": {"top_k": 5, "graph_depth": 1},
            "Comparison": {"top_k": 10, "graph_depth": 2},
            "Reasoning": {"top_k": 12, "graph_depth": 3},
            "Summarization": {"top_k": 15, "graph_depth": 2},
            "Relationship Discovery": {"top_k": 10, "graph_depth": 3},
            "Multi-hop Reasoning": {"top_k": 20, "graph_depth": 4},
            "Default": {"top_k": 5, "graph_depth": 2},
        }
    )

    retrieval_weight: float = Field(default=0.2)
    grounding_weight: float = Field(default=0.3)
    citation_weight: float = Field(default=0.2)
    graph_weight: float = Field(default=0.1)
    generation_weight: float = Field(default=0.2)

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_nested_delimiter="__", extra="ignore"
    )

    def export_settings(self) -> str:
        return self.model_dump_json(indent=4)


def load_settings() -> AppSettings:
    """Loads and validates all settings, creating necessary directories."""
    settings = AppSettings()

    try:
        # Validate and Create Dirs
        os.makedirs(settings.upload_dir, exist_ok=True)
        os.makedirs(settings.processed_dir, exist_ok=True)
        os.makedirs(settings.vector_store.chroma_directory, exist_ok=True)
        os.makedirs(settings.vector_store.faiss_directory, exist_ok=True)
        os.makedirs(settings.metadata_dir, exist_ok=True)
        os.makedirs(settings.feedback.feedback_directory, exist_ok=True)
        os.makedirs(settings.logging.log_directory, exist_ok=True)
        logger.info("Configuration loaded and validated successfully.")
    except Exception as e:
        logger.error(f"Configuration validation failed: {e}")

    return settings
