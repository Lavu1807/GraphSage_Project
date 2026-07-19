# The GraphSage 5-Stage Pipeline

GraphSage operates on a strict five-stage pipeline designed to guarantee data integrity from ingestion to generation.

## Stage 1: Document Ingestion
- **Input**: Raw bytes from PDF, DOCX, TXT, or MD files uploaded via Streamlit.
- **Processing**: Format-specific LangChain document loaders extract raw text.
- **Output**: An unstructured list of string documents.
- **Failure cases**: Corrupted PDF streams or unsupported encodings.
- **Related modules**: `ingestion/loader.py`

## Stage 2: Chunking and Metadata Enrichment
- **Input**: Raw text documents.
- **Processing**: Text is passed through a RecursiveCharacterTextSplitter. The system calculates cryptographic SHA-256 hashes for each chunk to support incremental indexing.
- **Output**: Array of `Chunk` objects containing the text snippet and relational Document IDs.
- **Failure cases**: Extremely long un-splittable tokens causing oversized chunks.
- **Related modules**: `ingestion/chunker.py`, `ingestion/metadata.py`

## Stage 3: Embedding Generation and Vector Indexing
- **Input**: Enriched `Chunk` arrays.
- **Processing**: The arrays are simultaneously embedded into dense semantic spaces (Sentence Transformers) and parsed by LLMs to extract entities. The outputs are indexed.
- **Output**: Persisted records in ChromaDB and Neo4j.
- **Failure cases**: Out of Memory (OOM) errors during bulk embedding, or LLM timeout during extraction.
- **Related modules**: `plugins/interfaces.py`, `ingestion/index_manager.py`

## Stage 4: Hybrid Retrieval
- **Input**: A natural language user query.
- **Processing**: The query is expanded into multiple perspectives. Vector search executes against ChromaDB, while graph traversal hunts explicit edges in Neo4j. The diverse results are fused and passed through a Cross-Encoder Reranker to filter out noise.
- **Output**: A highly distilled array of top-K relevant, verified context chunks.
- **Failure cases**: Disconnected graph nodes yielding zero structural paths.
- **Related modules**: `retrieval/hybrid_retriever.py`, `retrieval/query_expander.py`, `retrieval/reranker.py`

## Stage 5: Grounded Answer Generation
- **Input**: User query and reranked context array.
- **Processing**: The Prompt Builder fuses the context. The LLM generates a response. The Answer Verifier intercepts the response to check for hallucinations. Upon passing, Citations and Confidence scores are injected.
- **Output**: A fully formed JSON payload containing the grounded answer and analytics.
- **Failure cases**: LLM hallucinating beyond the context, triggering endless retry loops.
- **Related modules**: `llm/answer_generator.py`, `llm/answer_verifier.py`, `citations/citation_engine.py`, `evaluation/confidence_engine.py`
