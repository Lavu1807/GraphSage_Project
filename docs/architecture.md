# System Architecture

## System Overview
GraphSage operates as a deeply integrated local document intelligence system. Unlike traditional linear RAG applications, GraphSage branches processing into distinct semantic (vector) and structural (graph) streams, synchronizing them at query-time via cross-encoder fusion and verifiable generation.

## Component Responsibilities
- **Document Loader**: Parses unstructured bytes (PDF, DOCX) into raw textual strings using LangChain.
- **Chunk Processor**: Splits long documents into overlapping segments to preserve immediate context.
- **Metadata Manager**: Assigns persistent `Document` and `Chunk` IDs, and generates SHA-256 cryptographic hashes for versioning.
- **Embedding Model**: Generates dense numerical representations of chunks locally via `SentenceTransformers`.
- **Query Classifier**: Analyzes user input to determine if the query requires multi-hop graph traversal or simple vector lookup.
- **Query Expander**: Generates synonymous perspectives of the user query to maximize retrieval recall.
- **Cross-Encoder Reranker**: Provides absolute relevancy scoring to fuse disparate vector and graph arrays.
- **Entity Extractor**: Triggers a local LLM to perform Named Entity Recognition (NER) on raw text chunks.
- **Prompt Builder**: Synthesizes the final LLM prompt dynamically using the fused context and system instructions.
- **Answer Verifier**: A mathematical post-generation check to confirm generated statements exist in the retrieved context.
- **Citation Engine**: Injects explicit markdown references into the LLM payload.
- **Confidence Engine**: A 5-pillar heuristic scoring system evaluating pipeline health.

## Ingestion Architecture
Raw text passes into the `ChunkProcessor`. From there, it branches. One stream passes into the local `Embedding Model`, mapping into the vector spaces. The other stream is sent to the `EntityExtractor` to identify nodes and relationships.

## Retrieval Architecture
User queries are expanded and cast simultaneously to Vector and Graph storage. The outputs are inherently incompatible (string arrays vs node dictionaries). The `ContextFusion` module resolves them into a unified string format, which the `CrossEncoder` reranks to isolate the top-K relevant chunks.

## Graph Architecture
The graph is hosted natively in Neo4j. It utilizes a property graph model where nodes represent extracted concepts (e.g. `(Technology)`), and edges represent typed relationships (e.g. `[:IMPLEMENTS]`).

## Generation & Verification Flow
The LLM generates a draft response. The `AnswerVerifier` mathematically intercepts this draft. If the draft contains hallucinated facts ungrounded by the retrieved context, it is rejected and re-rolled with a stricter system prompt. 

## Data Storage Flow
- **ChromaDB**: Primary disk-based vector storage.
- **FAISS**: Secondary ephemeral memory-based vector storage for rapid prototyping.
- **Neo4j**: Disk-based graph storage.

## Architecture Diagram

```mermaid
flowchart TD
    UI[Streamlit UI]
    
    subgraph Ingestion
        L[Document Loader] --> C[Chunk Processor]
        C --> M[Metadata Manager]
    end
    
    subgraph Storage Flow
        M --> V[Embedding Model]
        V --> DB[(ChromaDB)]
        V -.-> F[(FAISS)]
        M --> EE[Entity Extractor]
        EE --> N[(Neo4j)]
    end

    subgraph Retrieval Flow
        UI --> QC[Query Classifier]
        QC --> QE[Query Expander]
        QE --> HR[Hybrid Retriever]
        HR --> DB
        HR --> N
        HR --> CF[Context Fusion]
        CF --> R[Cross-encoder Reranker]
    end
    
    subgraph Generation & Verification Flow
        R --> PB[Prompt Builder]
        PB --> LLM[LLM Provider]
        LLM --> AV{Answer Verifier}
        AV -- Fail --> LLM
        AV -- Pass --> CE[Citation Engine]
        CE --> CEng[Confidence Engine]
        CEng --> UI
    end
```

## Query Sequence Diagram

```mermaid
sequenceDiagram
    participant User
    participant App as Streamlit
    participant HR as Hybrid Retriever
    participant Vec as Vector Storage (ChromaDB)
    participant Graph as Knowledge Graph (Neo4j)
    participant Fusion as Context Fusion & Rerank
    participant Generative as LLM Generation
    participant Verifier as Answer Verifier
    
    User->>App: Submits Question
    App->>HR: retrieve_context()
    
    par Vector Search
        HR->>Vec: search_similar_vectors()
    and Graph Traversal
        HR->>Graph: traverse_entity_neighbors()
    end
    
    HR->>Fusion: fuse(vector_hits, graph_hits)
    Fusion-->>HR: top_k_reranked_context
    HR->>Generative: generate(context)
    Generative->>Verifier: evaluate_draft()
    
    alt Hallucination Detected
        Verifier-->>Generative: Retry (Strict Prompt)
        Generative->>Verifier: evaluate_draft()
    end
    
    Verifier-->>App: Validated Context + Citations
    App-->>User: Renders Final Answer
```
