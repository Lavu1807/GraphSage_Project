import time
from typing import Any

from retrieval.adaptive_retriever import AdaptiveRetriever
from utils.logger import get_logger
from utils.logging.memory_monitor import MemoryMonitor

logger = get_logger(__name__)


class BenchmarkRunner:
    """Executes performance and quality benchmarks against the GraphSage pipeline."""

    def __init__(self, adaptive_retriever: AdaptiveRetriever):
        self.retriever = adaptive_retriever
        self.monitor = MemoryMonitor()

    def benchmark_retrieval(self, query: str, strategy: str = "Hybrid") -> dict[str, Any]:
        """
        Runs retrieval while tracking exact latency, memory, and strategy.
        """
        # Save original state
        original_strategy_func = self.retriever.retriever.retrieve

        start_mem = self.monitor._get_current_memory_mb()
        t0 = time.time()

        # We simulate the strategy by passing it directly if we could,
        # but since AdaptiveRetriever loops, we will test the base HybridRetriever directly for pure strategy isolation.
        report = self.retriever.retriever.retrieve(query, strategy=strategy)

        latency_ms = (time.time() - t0) * 1000
        mem_stats = self.monitor.check_memory()

        chunk_ids = (
            [c.metadata.get("chunk_id", "") for c in report.retrieved_chunks]
            if report and report.retrieved_chunks
            else []
        )

        return {
            "query": query,
            "strategy": strategy,
            "latency_ms": latency_ms,
            "peak_memory_mb": mem_stats["peak_memory_mb"],
            "memory_increase_mb": mem_stats["memory_increase_mb"],
            "retrieved_count": len(chunk_ids),
            "chunk_ids": chunk_ids,
        }
