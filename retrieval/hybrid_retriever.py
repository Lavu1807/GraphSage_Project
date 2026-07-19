import time

import ollama
from langchain_core.documents import Document

from config import ADAPTIVE_RETRIEVAL_ENABLED, GRAPH_HOP_DEPTH, GRAPH_WEIGHT, VECTOR_WEIGHT
from graph.graph_manager import KnowledgeGraphManager
from retrieval.query_classifier import QueryClassifier
from retrieval.query_expander import QueryExpander
from retrieval.reranker import CrossEncoderReranker
from retrieval.retrieval_trace import FinalContext, GraphTrace, RetrievalTrace, RetrievedChunk
from retrieval.vector_store import VectorStoreManager
from utils.helpers import RetrievalContext
from utils.logger import get_logger

logger = get_logger(__name__)


class HybridRetriever:
    """
    Production-ready Hybrid Retrieval Engine with configurable strategies,
    caching, RRF ranking, and detailed analytics.
    """

    def __init__(
        self, vector_store: VectorStoreManager, graph_manager: KnowledgeGraphManager, llm_model: str
    ):
        """
        Initializes the Hybrid Retriever.
        """
        self.vector_store = vector_store
        self.graph_manager = graph_manager
        self.llm_model = llm_model

        self.hop_depth = GRAPH_HOP_DEPTH
        self.vector_weight = VECTOR_WEIGHT
        self.graph_weight = GRAPH_WEIGHT

        self.query_classifier = QueryClassifier(model_name=llm_model)
        self.reranker = CrossEncoderReranker()
        self.query_expander = QueryExpander(model_name=llm_model)

        # Caches
        self._graph_cache: dict[str, list[dict]] = {}
        self._vector_cache: dict[str, list[tuple[Document, float]]] = {}

    def extract_query_entities(self, query: str) -> list[str]:
        """Extracts important entities from the user query."""
        prompt = f"""
        Extract the most important key entities (nouns, concepts, names) from this query.
        Return ONLY a comma-separated list of entities. No explanations.
        Query: "{query}"
        """
        try:
            response = ollama.chat(
                model=self.llm_model, messages=[{"role": "user", "content": prompt}]
            )
            content = response["message"]["content"]
            entities = [e.strip() for e in content.split(",") if e.strip()]
            logger.info(f"Extracted query entities: {entities}")
            return entities
        except Exception as e:
            logger.error(f"Failed to extract entities: {e}")
            return []

    def vector_search(self, query: str, top_k: int = None) -> list[tuple[Document, float]]:
        """
        Performs semantic vector search with caching, returning documents and scores.
        """
        if query in self._vector_cache:
            logger.info("Using cached vector search results.")
            return self._vector_cache[query]

        start_time = time.time()
        k = top_k if top_k is not None else self.vector_store.top_k
        # similarity_search_with_score returns List[Tuple[Document, float]]
        docs_with_scores = self.vector_store.chroma_store.similarity_search_with_score(query, k=k)

        # Normalize scores (Min-Max normalization)
        if docs_with_scores:
            scores = [s for _, s in docs_with_scores]
            min_s, max_s = min(scores), max(scores)
            normalized = []
            for doc, score in docs_with_scores:
                # If distance-based (lower is better), invert it for similarity
                norm_score = (score - min_s) / (max_s - min_s) if max_s > min_s else 1.0
                # Assuming chroma returns distance, so we subtract from 1 to make it similarity
                sim_score = 1.0 - norm_score
                normalized.append((doc, sim_score))
            docs_with_scores = normalized

        self._vector_cache[query] = docs_with_scores
        logger.info(
            f"Vector search retrieved {len(docs_with_scores)} chunks in {time.time() - start_time:.2f}s"
        )
        return docs_with_scores

    def graph_search(self, entities: list[str], hops: int = None) -> list[tuple[dict, float]]:
        """
        Searches Neo4j for entities and traverses connections. Returns dicts and pseudo-scores.
        """
        return self.graph_expand(entities, hops if hops is not None else self.hop_depth)

    def graph_expand(self, start_entities: list[str], hops: int) -> list[tuple[dict, float]]:
        """
        Expands graph with caching and scoring based on path depth.
        """
        start_time = time.time()
        all_related = []
        seen_names = set()

        for entity in start_entities:
            cache_key = f"{entity}_{hops}"

            if cache_key in self._graph_cache:
                logger.info(f"Using cached graph traversal for entity: {entity}")
                related = self._graph_cache[cache_key]
            else:
                related = self.graph_manager.find_related_entities(entity, hops)
                self._graph_cache[cache_key] = related

            for rel in related:
                name = rel.get("name")
                if name and name not in seen_names:
                    # Assign a graph relevance score. E.g., closer hops = higher score.
                    # We approximate relevance using the length of the node_path (shorter = more relevant).
                    path_len = len(rel.get("node_path", []))
                    raw_score = 1.0 / (path_len + 1)
                    all_related.append((rel, raw_score))
                    seen_names.add(name)

        # Normalize graph scores
        if all_related:
            scores = [s for _, s in all_related]
            min_s, max_s = min(scores), max(scores)
            normalized = []
            for rel, score in all_related:
                norm_score = (score - min_s) / (max_s - min_s) if max_s > min_s else 1.0
                normalized.append((rel, norm_score))
            all_related = normalized

        logger.info(
            f"Graph traversal retrieved {len(all_related)} entities in {time.time() - start_time:.2f}s"
        )
        return all_related

    def apply_rrf(
        self,
        vector_results: list[tuple[Document, float]],
        graph_results: list[tuple[dict, float]],
        k_rrf: int = 60,
    ) -> tuple[list[Document], int]:
        """
        Applies Reciprocal Rank Fusion (RRF) to combine and deduplicate chunks.
        Returns the ranked unique chunks and the number of duplicates removed.
        """
        # Sort both lists by their normalized scores to establish ranks
        vector_sorted = sorted(vector_results, key=lambda x: x[1], reverse=True)
        graph_sorted = sorted(graph_results, key=lambda x: x[1], reverse=True)

        chunk_scores = {}
        chunk_objects = {}
        duplicates_removed = 0

        # Add vector chunks
        for rank, (doc, _) in enumerate(vector_sorted):
            text = doc.page_content.strip()
            if not text:
                continue
            if text not in chunk_scores:
                chunk_scores[text] = 0
                chunk_objects[text] = doc
            else:
                duplicates_removed += 1
            chunk_scores[text] += 1.0 / (k_rrf + rank + 1)

        # Add graph chunks (from source_chunk field)
        for rank, (rel, _) in enumerate(graph_sorted):
            text = rel.get("chunk")
            if not text or not text.strip():
                continue
            text = text.strip()

            if text not in chunk_scores:
                chunk_scores[text] = 0
                doc = Document(
                    page_content=text, metadata={"source": rel.get("source"), "from_graph": True}
                )
                chunk_objects[text] = doc
            else:
                duplicates_removed += 1

            chunk_scores[text] += 1.0 / (k_rrf + rank + 1)

        # Sort chunks by final RRF score
        ranked_items = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)
        final_chunks = [chunk_objects[text] for text, score in ranked_items]

        return final_chunks, duplicates_removed

    def merge_context(
        self, final_chunks: list[Document], graph_results: list[tuple[dict, float]]
    ) -> tuple[list[dict], list[str], list[str]]:
        """
        Extracts entities, relationships, and sources for the context.
        """
        graph_entities = []
        graph_relationships = []
        sources = set()

        for res, _ in graph_results:
            graph_entities.append({"name": res.get("name"), "description": res.get("description")})

            paths = res.get("path_descriptions", [])
            for path in paths:
                # Add to relationships uniquely based on source-target-type
                if not any(
                    r.get("source") == path.get("source") and r.get("target") == path.get("target")
                    for r in graph_relationships
                ):
                    graph_relationships.append(path)

            source = res.get("source")
            if source:
                sources.add(source)

        for doc in final_chunks:
            if "source" in doc.metadata and doc.metadata["source"]:
                sources.add(doc.metadata["source"])

        return graph_entities, graph_relationships, list(sources)

    def retrieve(self, query: str, strategy: str = "Hybrid") -> RetrievalContext:
        """
        Executes configurable Retrieval pipeline and returns a structured RetrievalContext.

        Args:
            query (str): The user query.
            strategy (str): "Vector Only", "Graph Only", or "Hybrid".

        Returns:
            RetrievalContext: Structured data object.
        """
        logger.info(f"Starting {strategy} Retrieval for query: '{query}'")

        stats = {
            "strategy": strategy,
            "vector_latency": 0.0,
            "graph_latency": 0.0,
            "fusion_latency": 0.0,
            "total_retrieved_chunks": 0,
            "duplicates_removed": 0,
            "graph_nodes_traversed": 0,
            "graph_relationships_traversed": 0,
            "classification": None,
        }

        vector_results = []
        graph_results = []

        # Initialize Explainable Trace
        trace = RetrievalTrace(query=query, retrieval_strategy=strategy)

        # Adaptive Retrieval Classification
        target_top_k = self.vector_store.top_k
        target_graph_depth = self.hop_depth

        if ADAPTIVE_RETRIEVAL_ENABLED:
            classification = self.query_classifier.classify(query)
            target_top_k = classification.get("recommended_top_k", target_top_k)
            target_graph_depth = classification.get("recommended_graph_depth", target_graph_depth)
            stats["classification"] = classification
            trace.query_type = classification.get("query_type", "Unknown")

        # Strategy: Vector with Multi-Query Expansion
        if strategy in ["Hybrid", "Vector Only"]:
            t0 = time.time()
            # 1. Expand query
            expanded_queries = self.query_expander.generate_queries(query)

            # 2. Retrieve for all queries
            retrieve_k = target_top_k * 2
            all_vector_results = []
            retrieval_counts = {}

            for eq in expanded_queries:
                res = self.vector_search(eq, top_k=retrieve_k)
                all_vector_results.append(res)
                retrieval_counts[eq] = len(res)

            # 3. Merge and deduplicate
            raw_vector_results, expander_dups_removed = self.query_expander.merge_results(
                all_vector_results
            )

            v_latency = time.time() - t0
            stats["vector_latency"] = v_latency
            stats["queries_generated"] = len(expanded_queries)
            stats["vector_retrieval_counts"] = retrieval_counts
            stats["vector_duplicates_removed"] = expander_dups_removed

            trace.add_vector_stage([{"score": s} for _, s in raw_vector_results], v_latency)

            # 4. Rerank the merged set
            t1 = time.time()
            docs_to_rerank = [doc for doc, score in raw_vector_results]
            reranked_docs = self.reranker.rerank_documents(
                query, docs_to_rerank, top_k=target_top_k
            )
            r_latency = time.time() - t1

            trace.add_rerank_stage(
                [{"score": doc.metadata.get("rerank_score", 0.0)} for doc in reranked_docs],
                r_latency,
            )

            # Reconstruct vector_results list for downstream fusion
            vector_results = []
            for doc in reranked_docs:
                vector_results.append((doc, doc.metadata.get("rerank_score", 1.0)))

        # Strategy: Graph
        if strategy in ["Hybrid", "Graph Only"]:
            t0 = time.time()
            entities = self.extract_query_entities(query)
            graph_results = self.graph_search(entities, hops=target_graph_depth)
            g_latency = time.time() - t0
            stats["graph_latency"] = g_latency

            stats["graph_nodes_traversed"] = len(graph_results)
            rel_count = sum(len(r[0].get("path_descriptions", [])) for r in graph_results)
            stats["graph_relationships_traversed"] = rel_count

            # Trace graph mapping
            g_traces = []
            for res, score in graph_results:
                g_traces.append(
                    GraphTrace(
                        entity=res.get("name", ""),
                        node_type=res.get("type", "Unknown"),
                        graph_relevance_score=score,
                        relationship_types=[
                            p.get("type", "") for p in res.get("path_descriptions", [])
                        ],
                    )
                )
            trace.add_graph_stage(g_traces, rel_count, g_latency)

        # Fusion & RRF Ranking
        t0 = time.time()
        final_chunks, duplicates_removed = self.apply_rrf(vector_results, graph_results)

        graph_entities, graph_relationships, sources = self.merge_context(
            final_chunks, graph_results
        )

        stats["fusion_latency"] = time.time() - t0
        stats["total_retrieved_chunks"] = len(final_chunks)
        stats["duplicates_removed"] = duplicates_removed

        # Build Final Trace Context
        trace_chunks = []
        for i, doc in enumerate(final_chunks):
            rc = RetrievedChunk(
                chunk_id=doc.metadata.get("chunk_id", ""),
                document_id=doc.metadata.get("document_id", ""),
                document_name=doc.metadata.get("document_name", ""),
                page_number=doc.metadata.get("page_number", 1),
                vector_similarity_score=doc.metadata.get("score", 0.0),
                rerank_score=doc.metadata.get("rerank_score", 0.0),
                retrieval_rank=i + 1,
                selected_by="Graph Traversal" if doc.metadata.get("from_graph") else "Reranker",
            )
            rc.explanation = trace.generate_explanation(rc)
            trace_chunks.append(rc)

        trace.final_context = FinalContext(
            retrieved_chunks=trace_chunks,
            graph_context=g_traces if strategy in ["Hybrid", "Graph Only"] else [],
            confidence_score=1.0,  # Placeholder, could be based on avg rerank scores
        )

        trace.summarize_trace()
        trace_path = trace.export_trace()

        logger.info(
            f"Retrieval complete. Context footprint - Chunks: {len(final_chunks)}, "
            f"Entities: {len(graph_entities)}, Duplicates Removed: {duplicates_removed}. Trace: {trace_path}"
        )

        metadata = {"sources": sources, "trace_file": trace_path}

        return RetrievalContext(
            retrieved_chunks=final_chunks,
            graph_entities=graph_entities,
            graph_relationships=graph_relationships,
            citations=[],  # To be populated by Answer Generator
            metadata=metadata,
            retrieval_statistics=stats,
        )
