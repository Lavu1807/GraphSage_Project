import os

# Ollama Configuration
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# Neo4j Configuration
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "password")

# LLM Configuration
DEFAULT_LLM_MODEL = os.environ.get("DEFAULT_LLM_MODEL", "llama3.2")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")  # 'ollama', 'openai', 'gemini'
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Document Ingestion Configuration
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", os.path.join("data", "uploads"))
PROCESSED_DIR = os.environ.get("PROCESSED_DIR", os.path.join("data", "processed"))
SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md"]

# Chunking Configuration
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 200))

# Vector Store Configuration
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHROMA_DB_DIR = os.environ.get("CHROMA_DB_DIR", os.path.join("data", "chroma"))
FAISS_INDEX_DIR = os.environ.get("FAISS_INDEX_DIR", os.path.join("data", "faiss"))
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "graphsage_collection")
TOP_K = int(os.environ.get("TOP_K", 5))

# Hybrid Retrieval Configuration
GRAPH_HOP_DEPTH = int(os.environ.get("GRAPH_HOP_DEPTH", 2))
VECTOR_WEIGHT = float(os.environ.get("VECTOR_WEIGHT", 0.7))
GRAPH_WEIGHT = float(os.environ.get("GRAPH_WEIGHT", 0.3))

# Reranker Configuration
RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_TOP_K = int(os.environ.get("RERANK_TOP_K", 5))

# Adaptive Retrieval Configuration
ADAPTIVE_RETRIEVAL_ENABLED = os.environ.get("ADAPTIVE_RETRIEVAL_ENABLED", "True").lower() in (
    "true",
    "1",
    "yes",
)
ADAPTIVE_RETRIEVAL_CONFIGS = {
    "Definition": {"top_k": 5, "graph_depth": 1},
    "Fact Lookup": {"top_k": 5, "graph_depth": 1},
    "Comparison": {"top_k": 10, "graph_depth": 2},
    "Reasoning": {"top_k": 12, "graph_depth": 3},
    "Summarization": {"top_k": 15, "graph_depth": 2},
    "Relationship Discovery": {"top_k": 10, "graph_depth": 3},
    "Multi-hop Reasoning": {"top_k": 20, "graph_depth": 4},
    "Default": {"top_k": TOP_K, "graph_depth": GRAPH_HOP_DEPTH},
}

# Metadata Configuration
METADATA_DIR = os.environ.get("METADATA_DIR", os.path.join(PROCESSED_DIR, "metadata"))

# Feedback Configuration
FEEDBACK_DIR = os.environ.get("FEEDBACK_DIR", os.path.join("data", "feedback"))

# Adaptive Retriever (Self-Healing) Thresholds
MIN_VECTOR_SCORE = float(os.environ.get("MIN_VECTOR_SCORE", 0.5))
MIN_RERANK_SCORE = float(os.environ.get("MIN_RERANK_SCORE", 0.5))
MIN_GRAPH_ENTITIES = int(os.environ.get("MIN_GRAPH_ENTITIES", 1))
MIN_CONTEXT_LENGTH = int(os.environ.get("MIN_CONTEXT_LENGTH", 1))
MAX_RETRY_ATTEMPTS = int(os.environ.get("MAX_RETRY_ATTEMPTS", 3))

# Confidence Engine Weights
RETRIEVAL_WEIGHT = float(os.environ.get("RETRIEVAL_WEIGHT", 0.2))
GROUNDING_WEIGHT = float(os.environ.get("GROUNDING_WEIGHT", 0.3))
CITATION_WEIGHT = float(os.environ.get("CITATION_WEIGHT", 0.2))
GRAPH_WEIGHT = float(os.environ.get("GRAPH_WEIGHT", 0.1))
GENERATION_WEIGHT = float(os.environ.get("GENERATION_WEIGHT", 0.2))
MIN_CONFIDENCE_THRESHOLD = float(os.environ.get("MIN_CONFIDENCE_THRESHOLD", 60.0))

# Ensure directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_DIR, exist_ok=True)
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
os.makedirs(METADATA_DIR, exist_ok=True)
os.makedirs(FEEDBACK_DIR, exist_ok=True)
