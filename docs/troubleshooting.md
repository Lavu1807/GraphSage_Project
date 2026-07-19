# Troubleshooting Guide

This guide covers common issues encountered while running GraphSage locally.

## Neo4j connection failure
**Symptom**: `GraphConnectionError` or "Cannot connect to Neo4j database."
**Solution**: Ensure your Neo4j instance is actually running. Check `.env` for `NEO4J__URI` and `NEO4J__PASSWORD`. If using Docker, ensure port 7687 is exposed.

## Missing environment variable
**Symptom**: `ConfigurationError` or Pydantic validation error on startup.
**Solution**: You must copy `.env.example` to `.env`. Ensure all required variables (especially `NEO4J__PASSWORD`) are populated.

## ChromaDB path issue
**Symptom**: `VectorStoreError` or "Could not initialize ChromaDB".
**Solution**: Delete the `data/chroma/` directory and restart the application. ChromaDB occasionally corrupts if the Python process is killed abruptly.

## FAISS index mismatch
**Symptom**: `FAISSError: dimension mismatch`.
**Solution**: You likely changed the `EMBEDDING__EMBEDDING_MODEL` in `.env` after previously processing documents. You must delete the `data/faiss/` folder so it can rebuild with the new vector dimensions.

## Embedding model download failure
**Symptom**: HuggingFace timeout or `SSLError` when starting the app.
**Solution**: The Sentence Transformers library requires internet access on the first run to download the model into the cache. Check your firewall or proxy settings.

## Unsupported document type
**Symptom**: `DocumentLoadingError`.
**Solution**: GraphSage currently supports `.pdf`, `.docx`, `.txt`, and `.md`. If you uploaded an unsupported format, remove it and try again.

## Empty retrieval result
**Symptom**: Queries return "I do not have enough context".
**Solution**: Ensure you actually processed documents. Check the Streamlit sidebar. If using the Adaptive Retriever, ensure `RETRIEVAL__SIMILARITY_THRESHOLD` is not set too high (e.g., above 0.8).

## LLM timeout
**Symptom**: `LLMGenerationError: ReadTimeout`.
**Solution**: Local LLMs (Ollama) can be slow on CPU. Increase `LLM__TIMEOUT` in your `.env` file to `120` or higher.

## Streamlit startup issue
**Symptom**: Address already in use.
**Solution**: Another Streamlit process is running on port 8501. Run `killall python` or specify a new port: `streamlit run app.py --server.port 8502`.

## Dependency conflict
**Symptom**: `ImportError` or `ModuleNotFoundError`.
**Solution**: Ensure your virtual environment is active. Run `pip install -r requirements.txt`. Do not mix system packages with the virtual environment.
