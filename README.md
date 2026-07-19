# GraphSage — Knowledge Graph RAG Platform

> An LLM-powered document intelligence platform that combines semantic vector retrieval with Neo4j knowledge graph traversal to generate grounded, contextual answers with verifiable source citations.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Enabled-green)
![Neo4j](https://img.shields.io/badge/Neo4j-GraphDB-blue?logo=neo4j&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

[Overview](#2-overview) • [Features](#3-key-features) • [Pipeline](#4-five-stage-rag-pipeline) • [Architecture](#5-system-architecture) • [Installation](#9-installation)

---

## 2. Overview
Traditional Retrieval-Augmented Generation (RAG) relies exclusively on semantic similarity via vector databases. While highly effective at finding specific paragraphs, vector-only RAG often fails at "multi-hop" reasoning—tasks that require understanding complex, deterministic relationships dispersed across multiple documents.

**GraphSage solves this.** By processing documents simultaneously into a standard vector index (ChromaDB/FAISS) and extracting structural relationships into a Knowledge Graph (Neo4j), GraphSage fuses semantic proximity with deterministic graph traversal. This results in LLM answers that are profoundly contextual, mathematically verified for hallucination prevention, and backed by structured, transparent citations.

## 3. Key Features
- **Document Ingestion**: Seamless ingestion of PDF, DOCX, TXT, and Markdown files.
- **Metadata-rich Chunking**: Recursive character chunking preserving hierarchical document metadata.
- **Local Embeddings**: Generation of high-quality local embeddings via Sentence Transformers.
- **Persistent Storage**: Robust vector storage via ChromaDB, with rapid in-memory FAISS retrieval capabilities.
- **Knowledge Graph Extraction**: Utilizes LLMs to extract entities, perform entity normalization, and generate typed relationships mapping directly into Neo4j graph construction.
- **Hybrid Retrieval**: Combines semantic vector similarity with multi-hop graph traversal.
- **Query Classification & Expansion**: Automatically categorizes user intent and expands queries into multi-perspective permutations.
- **Cross-encoder Reranking**: Re-scores fused graph/vector context aggressively to eliminate noise.
- **Verified Generation**: Dynamic prompt construction followed by strict answer verification to prevent hallucination, alongside heuristic confidence estimation.
- **Citation Generation**: Embeds verifiable source citations directly linked to specific chunks and page numbers.
- **Retrieval Traces & Feedback**: Generates total transparency retrieval traces and collects human feedback storage for continuous system evaluation.
- **Incremental Indexing**: SHA-256 chunk hashing ensures documents can be updated without rebuilding massive indexes.
- **Benchmarking Suite**: Comprehensive evaluation framework tracking retrieval and generation quality.

## 4. Five-Stage RAG Pipeline

- **Stage 1: Document ingestion**: Unstructured files are parsed into raw text by format-specific LangChain loaders.
- **Stage 2: Chunking and metadata enrichment**: Text is segmented into overlapping semantic chunks, mapped to stable Document IDs, and enriched with hashes.
- **Stage 3: Embedding generation and vector indexing**: Chunks are embedded via Sentence Transformers for ChromaDB, while an LLM synchronously extracts entities/relationships for Neo4j.
- **Stage 4: Hybrid retrieval using vector search, reranking, and graph traversal**: The user query triggers parallel searches across the vector space and graph structures. The disparate contexts are fused and re-scored via a Cross-Encoder reranker.
- **Stage 5: Grounded answer generation with citations and verification**: The LLM synthesizes the context into an answer, which is programmatically verified against the retrieved context to block hallucinations before being displayed to the user.

```mermaid
graph TD
    A[Stage 1: Document Ingestion] --> B[Stage 2: Chunking & Metadata]
    B --> C[Stage 3: Embedding & Indexing]
    C --> D[Stage 4: Hybrid Retrieval & Reranking]
    D --> E[Stage 5: Generation, Verification & Citations]
```

## 5. System Architecture

```mermaid
flowchart LR
    UI[Streamlit Interface]
    
    subgraph Ingestion
        L[Document Loader]
        C[Chunk Processor]
        M[Metadata Manager]
    end
    
    subgraph Storage
        V[Embedding Model]
        DB[(ChromaDB)]
        F[(FAISS)]
        N[(Neo4j Graph)]
        EE[Entity Extractor]
    end
    
    subgraph Retrieval
        QC[Query Classifier]
        QE[Query Expander]
        HR[Hybrid Retriever]
        R[Cross-encoder Reranker]
        CF[Context Fusion]
    end
    
    subgraph Generation
        PB[Prompt Builder]
        LLM[LLM Provider]
        AV{Answer Verifier}
        CE[Citation Engine]
        CEng[Confidence Engine]
    end
    
    subgraph Analytics
        FS[(Feedback Storage)]
        ES[Evaluation System]
    end

    UI --> L
    L --> C
    C --> M
    M --> V
    M --> EE
    EE --> N
    V --> DB
    V -.-> F
    
    UI --> QC
    QC --> QE
    QE --> HR
    HR --> DB
    HR --> N
    HR --> CF
    CF --> R
    
    R --> PB
    PB --> LLM
    LLM --> AV
    AV -- Fail --> LLM
    AV -- Pass --> CE
    CE --> CEng
    CEng --> UI
    UI -.-> FS
    FS -.-> ES
```

## 6. Retrieval Flow

The retrieval lifecycle executes as follows:
**User query → query classification → query expansion → vector retrieval → reranking → entity extraction → Neo4j traversal → context fusion → prompt generation → LLM answer → citation verification → confidence calculation → final response**.

**Roles**:
- **ChromaDB**: Primary persistent vector store identifying text that sounds semantically similar to the query.
- **FAISS**: A secondary, ephemeral vector store for high-speed in-memory retrieval prototyping. (Note: FAISS and ChromaDB serve the same semantic purpose but operate on different architectures).
- **Neo4j**: Deterministic graph memory used to traverse explicit edges between entities extracted from the text, fulfilling multi-hop dependencies.
- **Cross-encoder Reranker**: The vital bottleneck that assigns an absolute relevancy score to the fused vector/graph context, discarding irrelevant noise before generation.

## 7. Repository Structure
```text
GraphSage_Project/
├── core/                   # Centralized exception handling and recovery wrappers
├── config/                 # Pydantic settings and environment validation
├── docs/                   # Architectural diagrams and design documentation
├── evaluation/             # Pipeline benchmarking, metrics, and report generators
├── examples/               # Illustrative payloads and sample queries
├── feedback/               # Local JSON-based storage for user satisfaction analytics
├── ingestion/              # Document loading, chunking, and metadata management
├── llm/                    # Generative logic, entity extraction, and hallucination verification
├── plugins/                # Abstract base classes and dynamic provider registry
├── retrieval/              # Hybrid retrieval, vector storage, query expansion, and reranking
├── scripts/                # Utility scripts for validation and documentation generation
├── tests/                  # Automated pytest suite 
├── utils/                  # Cross-cutting logging and performance monitoring
├── .env.example            # Safe environment variable templates
├── app.py                  # Streamlit application entry point
├── pyproject.toml          # Pre-commit formatting and typing configurations
└── requirements.txt        # Runtime dependencies
```

## 8. Technology Stack

| Technology | Purpose in GraphSage |
|------------|---------|
| **Python** | Core backend language |
| **LangChain** | Orchestration, document loading, and primitive text splitting |
| **Neo4j** | Knowledge Graph storage for structural multi-hop relationships |
| **ChromaDB** | Primary persistent vector database |
| **FAISS** | Secondary in-memory vector database |
| **Sentence Transformers** | High-quality local dense vector embeddings |
| **Streamlit** | Interactive visual web application |
| **NetworkX** | Local in-memory graph visualization |

## 9. Installation

GraphSage is designed to run locally. Ensure you have Python 3.11+.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/GraphSage_Project.git
   cd GraphSage_Project
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows (PowerShell)
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   
   # Linux / macOS
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Start Neo4j locally:**
   - Install Neo4j Desktop or use Neo4j Community Edition locally.
   - Start a database and record your URI, username, and password.

5. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Open .env in your text editor and update NEO4J__PASSWORD
   ```

6. **Local Model Setup (if using Ollama):**
   ```bash
   ollama run llama3.2
   ```

7. **Launch Streamlit:**
   ```bash
   streamlit run app.py
   ```

## 10. Environment Variables

GraphSage uses `pydantic-settings`. All configurations are strictly validated. Use `.env.example` as your template.

```env
# --- Application ---
LOGGING__LOG_LEVEL=INFO

# --- LLM ---
LLM__PROVIDER=ollama
LLM__MODEL_NAME=llama3.2
LLM__OLLAMA_HOST=http://localhost:11434

# --- Neo4j ---
NEO4J__URI=bolt://localhost:7687
NEO4J__USERNAME=neo4j
NEO4J__PASSWORD=your_secure_password_here

# --- Embeddings ---
EMBEDDING__EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# --- Vector Stores ---
VECTOR_STORE__CHROMA_DIRECTORY=data/chroma
```
*(Never commit API keys or real passwords to version control.)*

## 11. Usage
- **Uploading a document**: Use the Streamlit sidebar file uploader to ingest supported formats.
- **Processing documents**: Click the "Process" button to trigger the Ingestion Pipeline (Chunking -> Embedding -> Graph Extraction).
- **Asking questions**: Enter your query into the main chat window.
- **Inspect citations**: Citations are embedded inline within the generated answer.
- **Reading confidence scores**: Expand the Confidence Report accordion beneath the answer to view the heuristic 0-100 reliability score.
- **Viewing retrieval traces**: Expand the Trace accordion to see exactly which vectors and graph nodes were passed to the Reranker.
- **Submitting feedback**: Click the thumbs-up/down buttons below answers to log feedback into the local JSON analytics store.

## 12. Example Queries
- *How are the major technologies in these documents connected?*
- *Which organization developed the framework discussed in the source?*
- *Compare the approaches presented in two uploaded documents.*
- *Which sources support the generated conclusion?*
- *Trace the relationship between a technology, its creator, and its use case.*
- *Summarize the main findings and cite the relevant pages.*

## 13. Illustrative Output
*(Note: This is an explicitly illustrative JSON schema representing GraphSage's internal data structures, not an actual benchmark output.)*

```json
{
  "query": "Trace the relationship between the software and its database.",
  "answer": "The CorePlatform software directly depends on PostgreSQL for its relational data storage, while caching operations are deferred to Redis [1].",
  "citations": [
    {
      "text": "The CorePlatform software directly depends on PostgreSQL",
      "document": "Architecture_Spec.pdf",
      "page_number": 12,
      "chunk_id": "DOC004_CH012"
    }
  ],
  "graph_paths": [
    "(CorePlatform)-[:DEPENDS_ON]->(PostgreSQL)"
  ],
  "verification_result": "PASSED",
  "confidence_level": 94.5
}
```

## 14. Evaluation
GraphSage includes an objective analytics suite (`evaluation/metrics.py`) that tracks the following implemented metrics:
- **Precision@K** and **Recall@K**
- **MRR** (Mean Reciprocal Rank) and **NDCG**
- **Citation coverage** (ratio of claims backed by verifiable chunks)
- **Grounding score** (LLM-evaluated fidelity metric)
- **Hallucination rate** (Frequency of Verification failures)
- **Retrieval latency** and **End-to-end latency**

## 15. Design Decisions
- **Sentence Transformers**: Ensures pipeline execution remains entirely local with zero data exfiltration.
- **ChromaDB vs FAISS**: ChromaDB is used as the primary persistent data store because it natively supports complex metadata filtering required for chunk tracing, while FAISS is retained strictly for high-speed, ephemeral memory tests.
- **Neo4j**: Essential because standard vector databases are fundamentally incapable of executing deterministic relational pathfinding (e.g. `(A)-[:DEPENDS_ON]->(B)`). Graph traversal complements vector similarity by bridging structural gaps.
- **Post-Retrieval Reranking**: Merging disparate node lists and vector strings creates noisy context that confuses generative LLMs. The Cross-Encoder acts as a vital bottleneck to sanitize context prior to generation.
- **Isolated Verification**: Citations and answer verification occur in a separate module (`AnswerVerifier`) after generation to provide an objective, programmatic check-and-balance against hallucination.
- **Incremental Indexing**: SHA-256 chunk hashing is strictly enforced so that adding one page to a corpus does not require rebuilding millions of embeddings from scratch.

## 16. Limitations
- Graph quality depends entirely on extraction quality; if the local LLM fails to recognize an entity during ingestion, the graph edge will not exist.
- Large documents dramatically increase processing time due to the `O(N)` scaling of generating embeddings and graph paths simultaneously.
- Retrieval quality depends heavily on chunking sizes and metadata overlap parameters.
- Local LLM generation quality is strictly bounded by the selected model (e.g., Llama 3 8B).
- Confidence scores are engineered heuristic estimates and should not be treated as statistically calibrated probabilities.
- Complex graph traversal queries natively add significant latency compared to purely dense vector searches.
- Highly noisy source documents (e.g., poorly formatted PDFs) degrade chunk integrity and citation accuracy.

## 17. Future Scope
- Migrating graph extraction processes to asynchronous queues.
- Exposing dynamic configuration for chunking parameters directly in the UI.

## 18. License
This project is licensed under the [MIT License](LICENSE).
