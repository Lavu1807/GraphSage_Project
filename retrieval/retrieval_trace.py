import json
import os
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from config import DEFAULT_LLM_MODEL
from utils.logger import get_logger

logger = get_logger(__name__)

TRACE_DIR = os.path.join("logs", "retrieval_traces")
os.makedirs(TRACE_DIR, exist_ok=True)


class RetrievedChunk(BaseModel):
    chunk_id: str = ""
    document_id: str = ""
    document_name: str = ""
    page_number: int = 1
    vector_similarity_score: float = 0.0
    rerank_score: float = 0.0
    retrieval_rank: int = -1
    selected_by: str = ""
    citation: str = ""
    explanation: str = ""


class GraphTrace(BaseModel):
    entity: str = ""
    node_type: str = ""
    graph_depth: int = 0
    traversal_path: list[str] = Field(default_factory=list)
    connected_entities: list[str] = Field(default_factory=list)
    relationship_types: list[str] = Field(default_factory=list)
    graph_relevance_score: float = 0.0


class FinalContext(BaseModel):
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    graph_context: list[GraphTrace] = Field(default_factory=list)
    retrieval_summary: str = ""
    confidence_score: float = 0.0


class RetrievalTrace(BaseModel):
    query: str
    query_type: str = "Unknown"
    retrieval_timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    retrieval_strategy: str = "Hybrid"
    total_chunks_retrieved: int = 0
    total_chunks_after_reranking: int = 0
    graph_nodes_traversed: int = 0
    graph_relationships_traversed: int = 0
    retrieval_latency: float = 0.0
    llm_provider: str = DEFAULT_LLM_MODEL

    stages: dict[str, Any] = Field(default_factory=dict)
    final_context: FinalContext | None = None

    def add_vector_stage(self, chunks: list[dict], latency: float):
        """Records the vector retrieval stage."""
        self.stages["vector_search"] = {
            "latency": latency,
            "chunks_retrieved": len(chunks),
            "top_score": chunks[0].get("score") if chunks else 0.0,
        }
        self.total_chunks_retrieved = len(chunks)

    def add_rerank_stage(self, chunks: list[dict], latency: float):
        """Records the cross-encoder reranking stage."""
        self.stages["reranking"] = {
            "latency": latency,
            "chunks_kept": len(chunks),
            "top_score": chunks[0].get("score") if chunks else 0.0,
        }
        self.total_chunks_after_reranking = len(chunks)

    def add_graph_stage(self, entities: list[GraphTrace], relationships_count: int, latency: float):
        """Records the knowledge graph traversal stage."""
        self.stages["graph_search"] = {
            "latency": latency,
            "nodes_traversed": len(entities),
            "relationships_traversed": relationships_count,
        }
        self.graph_nodes_traversed = len(entities)
        self.graph_relationships_traversed = relationships_count

    def generate_explanation(self, chunk: RetrievedChunk) -> str:
        """Generates a human-readable explanation for why a chunk was selected."""
        explanation = f"This chunk from '{chunk.document_name}' was selected because it "
        if chunk.selected_by == "Vector Search":
            explanation += f"achieved the #{chunk.retrieval_rank} highest semantic similarity score ({chunk.vector_similarity_score:.2f})."
        elif chunk.selected_by == "Reranker":
            explanation += f"was retained by the Cross-Encoder with a rerank score of {chunk.rerank_score:.2f}."
        elif chunk.selected_by == "Graph Traversal":
            explanation += "was connected to the query entities through graph relationships."
        else:
            explanation += "was deemed relevant by the retrieval pipeline."
        return explanation

    def summarize_trace(self) -> str:
        """Generates a plain-text summary of the retrieval process."""
        v_chunks = self.total_chunks_retrieved
        r_chunks = self.total_chunks_after_reranking
        nodes = self.graph_nodes_traversed
        rels = self.graph_relationships_traversed

        summary = (
            f"{v_chunks} chunks were initially retrieved using semantic search. "
            f"The Cross-Encoder reranked them and retained the top {r_chunks}. "
            f"Neo4j traversal expanded the context through {nodes} entities and {rels} relationships. "
        )
        if self.final_context:
            summary += f"The final prompt contained {len(self.final_context.retrieved_chunks)} document chunks."
            self.final_context.retrieval_summary = summary

        return summary

    def export_trace(self) -> str:
        """Exports the trace to a JSON file."""
        filename = f"trace_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(TRACE_DIR, filename)

        # Ensure summary is generated
        if self.final_context and not self.final_context.retrieval_summary:
            self.summarize_trace()

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(self.model_dump_json(indent=4))
            logger.info(f"Exported Retrieval Trace to {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"Failed to export trace: {e}")
            return ""

    @classmethod
    def load_trace(cls, filepath: str) -> "RetrievalTrace":
        """Loads a trace from a JSON file."""
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)
