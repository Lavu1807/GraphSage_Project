import time

from config import (
    MAX_RETRY_ATTEMPTS,
    MIN_CONTEXT_LENGTH,
    MIN_GRAPH_ENTITIES,
    MIN_RERANK_SCORE,
    MIN_VECTOR_SCORE,
)
from retrieval.hybrid_retriever import HybridRetriever
from utils.helpers import RetrievalAttempt, RetrievalContext, RetrievalReport
from utils.logger import get_logger

logger = get_logger(__name__)


class AdaptiveRetriever:
    """
    Self-Healing Retrieval Engine that automatically detects low-quality
    retrieval results and retries using progressively stronger strategies.
    Wraps the HybridRetriever without modifying its core implementation.
    """

    def __init__(self, hybrid_retriever: HybridRetriever):
        self.retriever = hybrid_retriever

    def evaluate_retrieval_quality(
        self, context: RetrievalContext
    ) -> tuple[float, dict[str, float]]:
        """
        Evaluates the quality of a retrieval context.
        Returns an overall quality score (0-1) and a dict of metrics.
        """
        metrics = {
            "chunk_count": len(context.retrieved_chunks),
            "graph_entities": len(context.graph_entities),
            "graph_relationships": len(context.graph_relationships),
            "avg_vector_similarity": 0.0,
            "avg_rerank_score": 0.0,
        }

        if metrics["chunk_count"] > 0:
            sims = [
                c.metadata.get("score", 0)
                for c in context.retrieved_chunks
                if "score" in c.metadata
            ]
            reranks = [
                c.metadata.get("rerank_score", 0)
                for c in context.retrieved_chunks
                if "rerank_score" in c.metadata
            ]

            if sims:
                metrics["avg_vector_similarity"] = sum(sims) / len(sims)
            if reranks:
                metrics["avg_rerank_score"] = sum(reranks) / len(reranks)

        # Simple heuristic quality score heavily weighted on the Cross-Encoder
        quality_score = (metrics["avg_vector_similarity"] * 0.3) + (
            metrics["avg_rerank_score"] * 0.7
        )
        if metrics["chunk_count"] == 0:
            quality_score = 0.0

        return quality_score, metrics

    def should_retry(self, metrics: dict[str, float]) -> tuple[bool, str]:
        """Checks if quality falls below configured thresholds."""
        if metrics["chunk_count"] < MIN_CONTEXT_LENGTH:
            return True, "Insufficient chunks retrieved"
        if metrics["avg_vector_similarity"] < MIN_VECTOR_SCORE:
            return (
                True,
                f"Low vector similarity ({metrics['avg_vector_similarity']:.2f} < {MIN_VECTOR_SCORE})",
            )
        if metrics["avg_rerank_score"] < MIN_RERANK_SCORE:
            return (
                True,
                f"Low rerank score ({metrics['avg_rerank_score']:.2f} < {MIN_RERANK_SCORE})",
            )
        if metrics["graph_entities"] < MIN_GRAPH_ENTITIES:
            return (
                True,
                f"Insufficient graph entities ({metrics['graph_entities']} < {MIN_GRAPH_ENTITIES})",
            )

        return False, "Quality Acceptable"

    def execute_strategy(self, query: str, attempt: int) -> tuple[RetrievalContext, str]:
        """
        Executes a specific retry strategy by temporarily overriding the
        HybridRetriever's instance attributes.
        """
        original_top_k = self.retriever.vector_store.top_k
        original_hop_depth = self.retriever.hop_depth

        strategy_name = "Default"
        context = None

        try:
            if attempt == 1:
                strategy_name = "Strategy 1: Increase top_k"
                self.retriever.vector_store.top_k = original_top_k * 2
                context = self.retriever.retrieve(query, strategy="Hybrid")

            elif attempt == 2:
                strategy_name = "Strategy 2: Increase graph traversal depth"
                self.retriever.hop_depth = original_hop_depth + 1
                context = self.retriever.retrieve(query, strategy="Hybrid")

            elif attempt == 3:
                strategy_name = "Strategy 3: Relax similarity threshold (fallback to larger top_k)"
                self.retriever.vector_store.top_k = original_top_k * 3
                context = self.retriever.retrieve(query, strategy="Hybrid")

            elif attempt >= 4:
                strategy_name = "Strategy 4: Use Vector-Only retrieval (Graph Expansion Failed)"
                context = self.retriever.retrieve(query, strategy="Vector Only")
        finally:
            # Always restore original configuration to avoid affecting subsequent queries
            self.retriever.vector_store.top_k = original_top_k
            self.retriever.hop_depth = original_hop_depth

        return context, strategy_name

    def generate_retry_report(
        self, history: list[RetrievalAttempt], best_context: RetrievalContext, best_score: float
    ) -> RetrievalReport:
        """Packages the attempts into a final report."""
        return RetrievalReport(
            total_attempts=len(history),
            selected_attempt=len(history),
            retrieval_quality_score=best_score,
            retry_history=history,
            final_context=best_context,
        )

    def retrieve(self, query: str) -> RetrievalReport:
        """Main entry point. Retrieves, evaluates, and retries if necessary."""
        history = []
        best_context = None
        best_score = -1.0

        logger.info(f"Self-Healing Retrieval started for query: '{query}'")

        # Initial Attempt (Attempt 0)
        t0 = time.time()
        context = self.retriever.retrieve(query, strategy="Hybrid")
        score, metrics = self.evaluate_retrieval_quality(context)
        latency = time.time() - t0

        history.append(
            RetrievalAttempt(
                attempt_number=0,
                strategy_used="Initial Configuration",
                retrieved_chunks=metrics["chunk_count"],
                average_similarity=metrics["avg_vector_similarity"],
                rerank_score=metrics["avg_rerank_score"],
                graph_nodes=metrics["graph_entities"],
                graph_relationships=metrics["graph_relationships"],
                retrieval_latency=latency,
            )
        )

        best_context = context
        best_score = score

        needs_retry, reason = self.should_retry(metrics)

        if not needs_retry:
            logger.info("Initial retrieval quality is acceptable. Returning context.")
            return self.generate_retry_report(history, best_context, best_score)

        logger.warning(f"Poor retrieval quality detected: {reason}. Initiating Self-Healing Loop.")

        # Self-Healing Loop
        for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
            logger.info(f"Executing Retry Attempt {attempt}...")
            t0 = time.time()
            context, strategy_name = self.execute_strategy(query, attempt)
            latency = time.time() - t0

            score, metrics = self.evaluate_retrieval_quality(context)

            history.append(
                RetrievalAttempt(
                    attempt_number=attempt,
                    strategy_used=strategy_name,
                    retrieved_chunks=metrics["chunk_count"],
                    average_similarity=metrics["avg_vector_similarity"],
                    rerank_score=metrics["avg_rerank_score"],
                    graph_nodes=metrics["graph_entities"],
                    graph_relationships=metrics["graph_relationships"],
                    retrieval_latency=latency,
                )
            )

            logger.info(
                f"Attempt {attempt} completed in {latency:.2f}s with strategy: {strategy_name}. Quality Score: {score:.2f}"
            )

            if score > best_score:
                best_score = score
                best_context = context

            needs_retry, reason = self.should_retry(metrics)
            if not needs_retry:
                logger.info(f"Self-Healing successful on attempt {attempt}.")
                break

        if needs_retry:
            logger.warning("Max retries reached. Returning the best context found.")

        return self.generate_retry_report(history, best_context, best_score)
