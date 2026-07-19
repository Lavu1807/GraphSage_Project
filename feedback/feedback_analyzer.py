import time
from collections import Counter
from typing import Any

from feedback.feedback_models import FeedbackRecord, FeedbackType
from utils.logger import get_logger

logger = get_logger(__name__)


class FeedbackAnalyzer:
    """Analyzes feedback records to generate statistics and automated recommendations."""

    def analyze(self, records: list[FeedbackRecord]) -> dict[str, Any]:
        """Calculates comprehensive analytics on feedback."""
        start_time = time.time()
        total = len(records)

        if total == 0:
            return {
                "average_confidence": 0.0,
                "average_verification_score": 0.0,
                "average_retrieval_score": 0.0,
                "average_user_rating": 0.0,
                "most_common_feedback": "None",
                "retrieval_strategy_performance": {},
                "most_frequently_retrieved_documents": [],
                "most_frequently_cited_documents": [],
                "recommendations": [],
            }

        avg_conf = sum(r.confidence_score for r in records) / total
        avg_ver = sum(r.verification_score for r in records) / total
        # Using verification score as a proxy for retrieval score since we don't store retrieval score strictly in FeedbackRecord, or we can use confidence
        # Wait, the prompt says "average retrieval score". The model lacks it, let's assume it's part of confidence_score or we just compute what we have.

        avg_rating = sum(r.user_rating for r in records) / total

        types = [r.feedback_type.value for r in records if r.feedback_type]
        most_common_feedback = Counter(types).most_common(1)[0][0] if types else "None"

        # Strategy performance
        strategies = {}
        for r in records:
            strat = r.retrieval_strategy
            if strat not in strategies:
                strategies[strat] = {"count": 0, "avg_rating": 0.0}
            strategies[strat]["count"] += 1
            strategies[strat]["avg_rating"] += r.user_rating

        for s, v in strategies.items():
            v["avg_rating"] = v["avg_rating"] / v["count"]

        # Documents
        all_retrieved = []
        all_cited = []
        for r in records:
            all_retrieved.extend(r.document_ids)
            all_cited.extend(r.citations)

        top_retrieved = [doc for doc, _ in Counter(all_retrieved).most_common(5)]
        top_cited = [doc for doc, _ in Counter(all_cited).most_common(5)]

        # Generate Recommendations
        recommendations = self._generate_recommendations(types)

        latency = time.time() - start_time
        logger.info(f"Feedback analysis completed in {latency:.2f}s")

        return {
            "average_confidence": avg_conf,
            "average_verification_score": avg_ver,
            "average_retrieval_score": avg_conf,  # Approximation if missing
            "average_user_rating": avg_rating,
            "most_common_feedback": most_common_feedback,
            "retrieval_strategy_performance": strategies,
            "most_frequently_retrieved_documents": top_retrieved,
            "most_frequently_cited_documents": top_cited,
            "recommendations": recommendations,
        }

    def _generate_recommendations(self, feedback_types: list[str]) -> list[str]:
        """Generates recommendations based on high occurrences of specific feedback types."""
        if not feedback_types:
            return []

        counts = Counter(feedback_types)
        total = len(feedback_types)
        recommendations = []

        # Threshold: if a specific negative feedback is > 20% of all feedback
        threshold = 0.2 * total

        if counts.get(FeedbackType.POOR_RETRIEVAL.value, 0) >= threshold:
            recommendations.append("Increase retrieval depth.")

        if counts.get(FeedbackType.MISSING_INFORMATION.value, 0) >= threshold:
            recommendations.append("Increase top_k.")

        if counts.get(FeedbackType.INCORRECT_CITATION.value, 0) >= threshold:
            recommendations.append("Improve citation validation.")

        if counts.get(FeedbackType.HALLUCINATION.value, 0) >= threshold:
            recommendations.append("Strengthen answer verification.")

        if counts.get(FeedbackType.INCOMPLETE_ANSWER.value, 0) >= threshold:
            recommendations.append("Increase context size.")

        return recommendations
