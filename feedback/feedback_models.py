from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class FeedbackType(str, Enum):
    HELPFUL = "Helpful"
    NOT_HELPFUL = "Not Helpful"
    INCORRECT_ANSWER = "Incorrect Answer"
    MISSING_INFORMATION = "Missing Information"
    INCORRECT_CITATION = "Incorrect Citation"
    HALLUCINATION = "Hallucination"
    INCOMPLETE_ANSWER = "Incomplete Answer"
    POOR_RETRIEVAL = "Poor Retrieval"
    OTHER = "Other"


class FeedbackRecord(BaseModel):
    feedback_id: str
    timestamp: float = Field(default_factory=lambda: datetime.now().timestamp())
    query: str
    answer: str
    document_ids: list[str]
    chunk_ids: list[str]
    graph_entities: list[str]
    graph_relationships: list[str]
    citations: list[str]
    retrieval_strategy: str
    confidence_score: float
    verification_score: float
    user_rating: int = Field(ge=1, le=5)
    feedback_type: FeedbackType
    optional_comment: str | None = None


class FeedbackSummary(BaseModel):
    total_feedback: int
    positive_feedback: int
    negative_feedback: int
    average_rating: float
    most_common_feedback: str
    improvement_recommendations: list[str]
