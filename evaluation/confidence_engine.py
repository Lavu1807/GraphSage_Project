import time

from config import (
    CITATION_WEIGHT,
    GENERATION_WEIGHT,
    GRAPH_WEIGHT,
    GROUNDING_WEIGHT,
    MIN_CONFIDENCE_THRESHOLD,
    RETRIEVAL_WEIGHT,
)
from retrieval.retrieval_trace import RetrievalTrace
from utils.helpers import (
    Citation,
    ConfidenceReport,
    RetrievalContext,
    RetrievalReport,
    VerificationReport,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class ConfidenceEngine:
    """
    Unified Confidence Engine that computes a single confidence score
    by evaluating retrieval quality, grounding, citations, and graph coverage.
    """

    def __init__(self):
        self.retrieval_weight = RETRIEVAL_WEIGHT
        self.grounding_weight = GROUNDING_WEIGHT
        self.citation_weight = CITATION_WEIGHT
        self.graph_weight = GRAPH_WEIGHT
        self.generation_weight = GENERATION_WEIGHT

    def calculate_retrieval_confidence(self, report: RetrievalReport) -> float:
        """Evaluates retrieval quality based on vector similarities, rerank scores, and expansion success."""
        if not report or not report.retry_history:
            return 0.0

        # Base score from Adaptive Retriever
        score = report.retrieval_quality_score * 100.0

        # Penalize if multiple attempts were needed
        penalty = (report.total_attempts - 1) * 5.0

        final_score = max(0.0, score - penalty)
        return min(100.0, final_score)

    def calculate_grounding_confidence(self, verification: VerificationReport) -> float:
        """Evaluates grounding based on the LLM's own verification score and hallucination count."""
        if not verification:
            return 0.0

        score = verification.grounding_score * 100.0

        # Heavy penalty for unsupported claims
        penalty = len(verification.unsupported_claims) * 15.0

        final_score = max(0.0, score - penalty)
        return min(100.0, final_score)

    def calculate_citation_confidence(self, answer: str, citations: list[Citation]) -> float:
        """Evaluates how well the answer is supported by citations."""
        if not answer or not citations:
            return 0.0

        # Very simple heuristic: Are there citations? Are their individual confidences high?
        avg_cit_conf = sum(c.confidence for c in citations) / len(citations)
        score = avg_cit_conf * 100.0

        return min(100.0, score)

    def calculate_graph_confidence(self, context: RetrievalContext) -> float:
        """Evaluates graph traversal quality and entity coverage."""
        if not context:
            return 0.0

        nodes = len(context.graph_entities)
        edges = len(context.graph_relationships)

        # Heuristic: Having at least a few nodes and relationships gives good confidence
        node_score = min(100.0, nodes * 20.0)
        edge_score = min(100.0, edges * 15.0)

        return (node_score * 0.4) + (edge_score * 0.6)

    def calculate_generation_confidence(
        self, answer: str, verification: VerificationReport
    ) -> float:
        """Evaluates the generation completeness and prompt adherence."""
        if not answer:
            return 0.0

        score = 100.0

        # Penalize if it's too short (maybe it failed to answer fully)
        if len(answer.split()) < 10:
            score -= 20.0

        # Penalize if verification status failed at any point
        if verification and verification.verification_status != "PASSED":
            score -= 30.0

        return max(0.0, min(100.0, score))

    def classify_confidence(self, score: float) -> str:
        """Maps numeric score to human-readable levels."""
        if score >= 95.0:
            return "Very High"
        elif score >= 80.0:
            return "High"
        elif score >= 60.0:
            return "Medium"
        elif score >= 40.0:
            return "Low"
        else:
            return "Very Low"

    def generate_confidence_report(
        self,
        retrieval_report: RetrievalReport,
        verification: VerificationReport,
        answer: str,
        citations: list[Citation],
        trace: RetrievalTrace = None,
    ) -> ConfidenceReport:
        """Computes the final unified confidence report."""
        start_time = time.time()

        r_score = self.calculate_retrieval_confidence(retrieval_report)
        gr_score = self.calculate_grounding_confidence(verification)
        c_score = self.calculate_citation_confidence(answer, citations)
        g_score = self.calculate_graph_confidence(
            retrieval_report.final_context if retrieval_report else None
        )
        gen_score = self.calculate_generation_confidence(answer, verification)

        overall = (
            (r_score * self.retrieval_weight)
            + (gr_score * self.grounding_weight)
            + (c_score * self.citation_weight)
            + (g_score * self.graph_weight)
            + (gen_score * self.generation_weight)
        )

        level = self.classify_confidence(overall)

        # Recommendations
        recommendations = []
        if overall < MIN_CONFIDENCE_THRESHOLD:
            if r_score < 50.0:
                recommendations.append("Retry retrieval with relaxed filters")
            if g_score < 50.0:
                recommendations.append("Increase graph depth for broader context")
            if gr_score < 50.0:
                recommendations.append("Regenerate answer with stricter grounding prompts")

        summary = "Confidence is acceptable."
        if recommendations:
            summary = "Confidence below threshold. Recommendations: " + " | ".join(recommendations)

        report = ConfidenceReport(
            overall_confidence=round(overall, 2),
            confidence_level=level,
            retrieval_score=round(r_score, 2),
            grounding_score=round(gr_score, 2),
            citation_score=round(c_score, 2),
            graph_score=round(g_score, 2),
            generation_score=round(gen_score, 2),
            hallucination_risk="High" if gr_score < 70.0 else "Low",
            confidence_summary=summary,
        )

        latency = time.time() - start_time
        logger.info(
            f"Confidence Engine completed in {latency:.2f}s. Final Score: {overall:.2f} ({level})"
        )
        if recommendations:
            logger.warning(f"Low confidence detected: {summary}")

        return report
