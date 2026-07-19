# Architecture Review

## Overview
GraphSage employs a highly modular, decoupled architecture following a strict 5-stage RAG pipeline (Ingestion, Chunking/Metadata, Indexing, Hybrid Retrieval, Verified Generation). The system aggressively separates concerns by encapsulating persistent dependencies behind robust, hot-swappable interfaces.

## Strengths
- **Modular Plugin Framework**: The introduction of `plugins/manager.py` and `plugins/interfaces.py` successfully decouples business logic from specific vendor implementations (e.g., swapping `Ollama` for `OpenAI` requires zero logic changes).
- **Graceful Degradation**: The `core/recovery.py` module and the `@safe_execution` decorator act as a structural shield, ensuring that catastrophic subsystem failures (e.g., Neo4j connection timeout) trigger graceful fallbacks rather than pipeline crashes.
- **Strict Separation of Concerns**: The `AnswerVerifier` operates in a completely different domain from the `AnswerGenerator`. This separation forces an objective check against hallucination.
- **Single Source of Truth Configuration**: Centralizing configuration via `pydantic-settings` in `config/` prevents scattered, hardcoded magic numbers across the repository.
- **Traceability**: `MetadataManager` generating strict relational hashes ensures chunks are perfectly traceable to their parent documents.

## Weaknesses
- **Synchronous Extraction Bottleneck**: The ingestion pipeline blocks on the `LLMExtractor` traversing every chunk sequentially to build the Knowledge Graph, leading to `O(N)` scaling issues for large document uploads.
- **Memory Retention during Reranking**: The fusion of Vector chunks and Graph nodes creates massive arrays of unstructured string data that are retained in memory simultaneously during Cross-Encoder processing, risking OOM (Out of Memory) on constrained local devices.
- **Tight Coupling in Testing**: While fixtures are mocked, the integration test suites occasionally require the `PluginManager` to bootstrap fully, slowing down local CI execution.

## Recommended Improvements
1. **Asynchronous Parallelization**: Refactor the ingestion pipeline to dispatch vector embeddings and graph extractions to a multiprocessing pool or `asyncio.gather` queue.
2. **Streaming Reranker**: Convert the `CrossEncoder` to process chunks using Python generators (`yield`) rather than evaluating massive static lists in memory simultaneously.
3. **Dedicated Configuration Overrides for Tests**: Decouple the `pydantic` configuration loader inside `tests/conftest.py` so unit tests do not accidentally read from the global `.env` file.
