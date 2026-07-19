import os

# Default directories
UPLOAD_DIR = os.path.join("data", "uploads")
PROCESSED_DIR = os.path.join("data", "processed")
CHROMA_DB_DIR = os.path.join("data", "chroma")
FAISS_INDEX_DIR = os.path.join("data", "faiss")
METADATA_DIR = os.path.join(PROCESSED_DIR, "metadata")
FEEDBACK_DIR = os.path.join("data", "feedback")
LOGS_DIR = os.path.join("logs")

SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md"]

# Default values
DEFAULT_LLM_MODEL = "llama3.2"
DEFAULT_LLM_PROVIDER = "ollama"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_NEO4J_URI = "bolt://localhost:7687"
