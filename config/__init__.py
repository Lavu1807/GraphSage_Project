from config.settings import load_settings

app_settings = load_settings()

# Ensure backward compatibility by re-exporting flat variables
OLLAMA_HOST = app_settings.llm.ollama_host
NEO4J_URI = app_settings.neo4j.uri
NEO4J_USER = app_settings.neo4j.username
NEO4J_PASSWORD = app_settings.neo4j.password

DEFAULT_LLM_MODEL = app_settings.llm.model_name
LLM_PROVIDER = app_settings.llm.provider
OPENAI_API_KEY = app_settings.llm.openai_api_key
GEMINI_API_KEY = app_settings.llm.gemini_api_key

UPLOAD_DIR = app_settings.upload_dir
PROCESSED_DIR = app_settings.processed_dir
SUPPORTED_EXTENSIONS = app_settings.supported_extensions

CHUNK_SIZE = app_settings.chunk_size
CHUNK_OVERLAP = app_settings.chunk_overlap

EMBEDDING_MODEL = app_settings.embedding.embedding_model
CHROMA_DB_DIR = app_settings.vector_store.chroma_directory
FAISS_INDEX_DIR = app_settings.vector_store.faiss_directory
COLLECTION_NAME = app_settings.vector_store.collection_name
TOP_K = app_settings.retrieval.top_k

GRAPH_HOP_DEPTH = app_settings.retrieval.graph_depth
VECTOR_WEIGHT = app_settings.vector_weight
GRAPH_WEIGHT = app_settings.graph_weight

# Add Reranker config explicitly since it was used in code
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP_K = app_settings.retrieval.rerank_top_k

ADAPTIVE_RETRIEVAL_ENABLED = app_settings.adaptive_retrieval_enabled
ADAPTIVE_RETRIEVAL_CONFIGS = app_settings.adaptive_retrieval_configs

METADATA_DIR = app_settings.metadata_dir
FEEDBACK_DIR = app_settings.feedback.feedback_directory

MIN_VECTOR_SCORE = app_settings.retrieval.similarity_threshold
MIN_RERANK_SCORE = 0.5
MIN_GRAPH_ENTITIES = 1
MIN_CONTEXT_LENGTH = 1
MAX_RETRY_ATTEMPTS = app_settings.evaluation.max_retry_attempts

RETRIEVAL_WEIGHT = app_settings.retrieval_weight
GROUNDING_WEIGHT = app_settings.grounding_weight
CITATION_WEIGHT = app_settings.citation_weight
GRAPH_WEIGHT = app_settings.graph_weight
GENERATION_WEIGHT = app_settings.generation_weight
MIN_CONFIDENCE_THRESHOLD = app_settings.evaluation.confidence_threshold
