# GraphSage Developer Interview Guide

This document provides a developer-facing cheat sheet for communicating the system's value, architecture, and technical depth during an interview.

## 30-Second Project Explanation
"GraphSage is a local, AI-powered document intelligence platform that solves the 'multi-hop reasoning' problem in standard RAG systems. While traditional RAG uses only semantic vector search, GraphSage simultaneously extracts structured relationships into a Neo4j Knowledge Graph. By fusing vector proximity with deterministic graph traversal, and filtering it through a cross-encoder, it generates answers that are mathematically verified against hallucinations and backed by structured citations."

## Two-Minute Architecture Explanation
"The system is built on a 5-stage pipeline wrapped in a hot-swappable plugin architecture. 
First, documents are parsed and chunked, with metadata cryptographically hashed for incremental indexing. 
Second, chunks are processed in parallel: text is embedded into ChromaDB via Sentence Transformers, while local LLMs extract typed relationships into Neo4j. 
Third, user queries trigger a hybrid retrieval—combining vector similarity and graph neighbors—which is then aggressively filtered by an `ms-marco` cross-encoder. 
Fourth, if the context is poor, an Adaptive loop self-heals by relaxing search thresholds. 
Finally, the LLM generates an answer, which an independent AnswerVerifier intercepts to prevent hallucinations, appending structured citations and a 5-pillar Confidence Score."

## End-to-End Query Flow
1. **Query Input**: User asks a question.
2. **Expansion**: Query is expanded into multiple perspectives.
3. **Vector Search**: ChromaDB finds semantically similar chunks.
4. **Graph Traversal**: Neo4j traverses neighbors of extracted entities.
5. **Fusion & Rerank**: Results are merged and re-scored by a Cross-Encoder.
6. **Generation**: LLM produces a grounded response.
7. **Verification**: Verifier ensures all claims exist in the context.
8. **Confidence Engine**: Calculates a 0-100 reliability score.
9. **Return**: UI renders Answer, Citations, and Retrieval Trace.

## Five Important Design Decisions
1. **Cross-Encoder Sanitization**: Used because merging Vector and Graph results creates highly disparate, noisy context.
2. **Abstract Plugin Manager**: Adopted to ensure the core logic never breaks when swapping LLM providers.
3. **Adaptive Retry Loops**: Implemented to self-heal bad retrievals before wasting LLM cycles.
4. **Isolated Verification**: The `AnswerVerifier` operates independently of the generative LLM to provide an objective check against hallucination.
5. **Incremental SHA-256 Indexing**: Crucial for scalability, allowing surgical updates without rebuilding indexes.

## Five Trade-offs
1. **ChromaDB vs FAISS**: Chose Chroma for persistence at the cost of the raw RAM-speed FAISS provides.
2. **Hybrid vs Vector-only**: Chose Hybrid for accuracy at the cost of massive ingestion overhead (LLM graph extraction).
3. **Local vs Cloud LLM**: Chose Local (Ollama) for data privacy at the cost of generation speed and reasoning capabilities.
4. **Reranking vs Bi-encoder**: Added Reranking for precision at the cost of retrieval latency.
5. **Dynamic Prompting vs Static**: Dynamic prompts improve accuracy but make testing and debugging much harder.

## Five Limitations
1. Graph quality depends entirely on extraction quality; if the LLM misses an entity, the edge vanishes.
2. Large documents dramatically increase processing time due to `O(N)` scaling.
3. Heavy utilization of embedding arrays and cross-encoders requires significant local RAM.
4. The 0-100 confidence score is an engineered heuristic, not a calibrated statistical probability.
5. Citation quality relies on initial document loaders preserving structure perfectly.

## Common Interviewer Questions
**Q: Why did you use Neo4j instead of just sticking to Vector Search?**
A: Vector search is great for finding paragraphs that *sound* alike, but it fails at structural queries like "What does software X depend on?". Neo4j allows us to traverse deterministic relationships, answering multi-hop questions that vector similarity cannot piece together.

**Q: How do you handle hallucination?**
A: We implemented an `AnswerVerifier`. Before the user sees the output, this module checks every factual claim made by the LLM against the raw retrieved context. If a claim isn't grounded, the system throws a `VerificationError` and automatically prompts the LLM to regenerate with stricter instructions.

**Q: If I swap the LLM provider, does the whole app break?**
A: No. We implemented a strict `PluginManager` with `abc.ABC` interfaces. Providers like `Ollama` or `OpenAI` are just implementations of the `LLMProvider` interface. You can hot-swap them via the `.env` file without changing a single line of business logic.
