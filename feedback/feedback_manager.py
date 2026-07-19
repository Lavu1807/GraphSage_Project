import uuid
from typing import Any

from feedback.feedback_analyzer import FeedbackAnalyzer
from feedback.feedback_models import FeedbackRecord, FeedbackSummary, FeedbackType
from feedback.feedback_store import FeedbackStore
from utils.helpers import AnswerResponse, ConfidenceReport, RetrievalReport
from utils.logger import get_logger

logger = get_logger(__name__)


class FeedbackManager:
    """
    Unified manager for collecting, storing, and analyzing human feedback.
    Acts as the continuous improvement layer for GraphSage.
    """

    def __init__(self):
        self.store = FeedbackStore()
        self.analyzer = FeedbackAnalyzer()

    def submit_feedback(
        self,
        query: str,
        answer_response: AnswerResponse,
        retrieval_report: RetrievalReport,
        confidence_report: ConfidenceReport,
        user_rating: int,
        feedback_type: FeedbackType,
        optional_comment: str = None,
    ) -> str:
        """
        Creates and stores a new FeedbackRecord by reading from existing module outputs.
        """
        feedback_id = str(uuid.uuid4())

        # Extract data carefully without modifying the original objects
        doc_ids = []
        chunk_ids = []
        if retrieval_report and retrieval_report.final_context:
            context = retrieval_report.final_context
            for chunk in context.retrieved_chunks:
                if hasattr(chunk, "metadata"):
                    chunk_ids.append(chunk.metadata.get("chunk_id", ""))
                    doc_ids.append(chunk.metadata.get("document_name", ""))

        # Deduplicate docs
        doc_ids = list(set(d for d in doc_ids if d))
        chunk_ids = list(set(c for c in chunk_ids if c))

        graph_entities = []
        graph_relationships = []
        if retrieval_report and retrieval_report.final_context:
            graph_entities = [
                e.get("name", "") for e in retrieval_report.final_context.graph_entities
            ]
            # Convert relationships to string representation for storage
            graph_relationships = [
                f"{r.get('source')} -[{r.get('type')}]-> {r.get('target')}"
                for r in retrieval_report.final_context.graph_relationships
            ]

        citations = []
        if answer_response and answer_response.citations:
            citations = [c.source_document for c in answer_response.citations]

        strategy = (
            retrieval_report.retry_history[-1].strategy_used
            if retrieval_report and retrieval_report.retry_history
            else "Unknown"
        )

        conf_score = confidence_report.overall_confidence if confidence_report else 0.0
        ver_score = (
            answer_response.verification_report.grounding_score
            if answer_response and answer_response.verification_report
            else 0.0
        )

        record = FeedbackRecord(
            feedback_id=feedback_id,
            query=query,
            answer=answer_response.answer if answer_response else "",
            document_ids=doc_ids,
            chunk_ids=chunk_ids,
            graph_entities=graph_entities,
            graph_relationships=graph_relationships,
            citations=citations,
            retrieval_strategy=strategy,
            confidence_score=conf_score,
            verification_score=ver_score,
            user_rating=user_rating,
            feedback_type=feedback_type,
            optional_comment=optional_comment,
        )

        success = self.store.save(record)
        if success:
            logger.info(f"New feedback submitted: {feedback_type.value}, Rating: {user_rating}")
            # Optionally trigger quick analysis to see if we need a recommendation
            recs = self.analyzer._generate_recommendations([feedback_type.value])
            if recs:
                logger.info(f"Generated Recommendation based on recent feedback: {recs}")

        return feedback_id

    def get_feedback(self, feedback_id: str) -> FeedbackRecord | None:
        """Retrieves a specific feedback record."""
        return self.store.get(feedback_id)

    def update_feedback(self, feedback_id: str, updates: dict[str, Any]) -> bool:
        """Updates specific fields of an existing feedback record."""
        record = self.get_feedback(feedback_id)
        if not record:
            return False

        # Update fields dynamically
        for k, v in updates.items():
            if hasattr(record, k):
                setattr(record, k, v)

        return self.store.save(record)

    def delete_feedback(self, feedback_id: str) -> bool:
        """Deletes a feedback record."""
        return self.store.delete(feedback_id)

    def get_feedback_statistics(self) -> dict[str, Any]:
        """Returns deep analytics on all collected feedback."""
        records = self.store.get_all()
        return self.analyzer.analyze(records)

    def generate_feedback_summary(self) -> FeedbackSummary:
        """Generates a high-level summary suitable for dashboards."""
        records = self.store.get_all()
        total = len(records)

        if total == 0:
            return FeedbackSummary(
                total_feedback=0,
                positive_feedback=0,
                negative_feedback=0,
                average_rating=0.0,
                most_common_feedback="None",
                improvement_recommendations=[],
            )

        positive = sum(1 for r in records if r.user_rating >= 4)
        negative = sum(1 for r in records if r.user_rating <= 2)
        avg_rating = sum(r.user_rating for r in records) / total

        stats = self.analyzer.analyze(records)

        return FeedbackSummary(
            total_feedback=total,
            positive_feedback=positive,
            negative_feedback=negative,
            average_rating=avg_rating,
            most_common_feedback=stats["most_common_feedback"],
            improvement_recommendations=stats["recommendations"],
        )
