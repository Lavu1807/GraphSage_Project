# Design Decisions

This document outlines the rationale behind the major architectural and technical choices made in GraphSage.

## ChromaDB versus FAISS
**Decision**: Use ChromaDB as the primary vector store, retaining FAISS as an optional backend.
**Rationale**: FAISS is exceptionally fast for raw matrix multiplication but lacks native persistence and metadata filtering out of the box. ChromaDB provides built-in persistence, strong metadata querying (crucial for chunk mapping), and ease of use, making it superior for a durable document system.

## Vector Retrieval versus Graph Traversal
**Decision**: Implement a Hybrid approach running both simultaneously.
**Rationale**: Vector retrieval excels at semantic similarity ("Find documents talking about X"). However, it fails at deterministic multi-hop relationships ("What software does X depend on?"). By mapping relationships into Neo4j, the system traverses edges directly, fusing factual relationships with semantic context.

## Bi-encoder versus Cross-encoder
**Decision**: Use Bi-encoders (Sentence Transformers) for fast initial retrieval, followed by a Cross-Encoder for reranking.
**Rationale**: Bi-encoders pre-compute vectors, allowing for millisecond search times across millions of documents, but they lose nuance. Cross-encoders compare the query and document simultaneously, yielding highly accurate absolute scores, but are too slow to run across the entire database. Fusing Graph and Vector results creates noisy data; the Cross-encoder acts as the necessary bottleneck to sanitize this context.

## Fixed versus Adaptive Retrieval
**Decision**: Implement an `AdaptiveRetriever` that wraps the base retrieval logic.
**Rationale**: Hardcoded parameters (like `top_k=5`) are brittle. If initial retrieval yields terrible context, generating an answer is useless. The Adaptive approach measures intermediate metrics (e.g. average vector score) and automatically retries with relaxed constraints before failing.

## Local versus Hosted LLMs
**Decision**: Support both via a `PluginManager`, but design heavily around local execution (e.g., Ollama).
**Rationale**: Hosted providers (OpenAI) are faster, but present critical data privacy risks for enterprise analysis. Operating locally guarantees zero data exfiltration.

## Chunk Size and Overlap
**Decision**: Utilize a strict recursive character splitter with substantial overlap.
**Rationale**: Without overlap, sentences split at the boundary lose contextual meaning, degrading both vector and graph extraction quality.

## Incremental Indexing
**Decision**: Use SHA-256 chunk hashing.
**Rationale**: Without incremental indexing, adding a single new page to a massive corpus requires regenerating all vectors. By hashing documents, the index manager surgically drops and replaces only chunks that changed.

## Citation Preservation
**Decision**: Implement an isolated `CitationEngine`.
**Rationale**: LLMs hallucinate sources. By forcing the LLM to output specific marker tokens, and resolving those tokens against the deterministic `MetadataManager` records, citations remain mathematically tied to the original uploaded files.

## Confidence Scoring
**Decision**: Build a 5-pillar heuristic `ConfidenceEngine`.
**Rationale**: Pure LLM output lacks probability calibration. By independently measuring Retrieval Density, Grounding Scores, and Citation Coverage, the system assigns a deterministic confidence score (0-100) that warns users when an answer is built on shaky context.
