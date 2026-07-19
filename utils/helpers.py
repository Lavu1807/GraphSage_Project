from dataclasses import dataclass, field
from typing import Any


@dataclass
class Entity:
    """Represents an entity extracted from documents."""

    id: str
    name: str
    entity_type: str
    description: str
    source_doc: str
    source_chunk: str


@dataclass
class Relationship:
    """Represents a relationship between entities."""

    source: str
    target: str
    relation_type: str
    description: str
    source_doc: str


@dataclass
class Citation:
    """Represents a verifiable citation for a claim."""

    source_document: str
    source_text: str
    page_number: int
    chunk_number: int
    similarity_score: float
    confidence: float
    clickable_link: str
    claim: str = ""
    reasoning_path: list[str] = field(default_factory=list)


@dataclass
class VerificationReport:
    """Structured report of answer verification."""

    verification_status: str
    grounding_score: float
    unsupported_claims: list[str]
    missing_citations: list[str]
    confidence: float
    verification_summary: str


@dataclass
class AnswerResponse:
    """Structured response object containing answer and extensive metadata."""

    answer: str
    citations: list[Citation]
    supporting_chunks: int
    graph_paths: int
    confidence: float
    response_metadata: dict[str, Any]
    verification_report: VerificationReport = None
    confidence_report: Any = (
        None  # Set to Any to avoid circular import issues if placed above ConfidenceReport
    )


@dataclass
class RetrievalContext:
    """Structured context output from the Hybrid Retriever."""

    retrieved_chunks: list[Any]
    graph_entities: list[dict]
    graph_relationships: list[dict]
    citations: list[Any]
    metadata: dict[str, Any]
    retrieval_statistics: dict[str, Any]


@dataclass
class RetrievalAttempt:
    """Records metrics for a single retrieval attempt."""

    attempt_number: int
    strategy_used: str
    retrieved_chunks: int
    average_similarity: float
    rerank_score: float
    graph_nodes: int
    graph_relationships: int
    retrieval_latency: float


@dataclass
class RetrievalReport:
    """Final output from Adaptive Retriever."""

    total_attempts: int
    selected_attempt: int
    retrieval_quality_score: float
    retry_history: list[RetrievalAttempt]
    final_context: RetrievalContext


@dataclass
class ConfidenceReport:
    """Unified confidence scoring report."""

    overall_confidence: float
    confidence_level: str
    retrieval_score: float
    grounding_score: float
    citation_score: float
    graph_score: float
    generation_score: float
    hallucination_risk: str
    confidence_summary: str
