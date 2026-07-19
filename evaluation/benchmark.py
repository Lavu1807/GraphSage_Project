import time
from typing import Any

from evaluation.benchmark_runner import BenchmarkRunner
from evaluation.report_generator import ReportGenerator
from utils.logger import get_logger

logger = get_logger(__name__)


class GraphSageBenchmark:
    """
    Unified facade for benchmarking the GraphSage platform.
    Coordinates runners, metric calculation, and report generation.
    """

    def __init__(self, runner: BenchmarkRunner):
        self.runner = runner
        self.reporter = ReportGenerator()

    def run_strategy_comparison(self, queries: list[str]) -> dict[str, Any]:
        """
        Runs a comprehensive benchmark comparing Vector Only, Graph Only, and Hybrid retrieval strategies.
        """
        logger.info(f"Starting Strategy Comparison Benchmark for {len(queries)} queries...")
        strategies = ["Vector Only", "Graph Only", "Hybrid"]
        results = []

        avg_latencies = {s: 0.0 for s in strategies}

        for strategy in strategies:
            total_lat = 0.0
            logger.info(f"Benchmarking Strategy: {strategy}")
            for q in queries:
                res = self.runner.benchmark_retrieval(q, strategy)
                results.append(res)
                total_lat += res["latency_ms"]

            avg = total_lat / len(queries) if queries else 0.0
            avg_latencies[strategy] = avg
            logger.info(f"Average Latency for {strategy}: {avg:.2f}ms")

        # Generate Output Reports
        timestamp = int(time.time())
        self.reporter.export_json({"results": results}, f"benchmark_{timestamp}.json")
        self.reporter.export_csv(results, f"benchmark_{timestamp}.csv")
        self.reporter.plot_latency_comparison(avg_latencies, f"latency_plot_{timestamp}.png")

        summary = {
            "Total Queries Evaluated": len(queries),
            "Strategies Tested": strategies,
            "Average Latencies (ms)": avg_latencies,
        }
        self.reporter.export_markdown(
            "Strategy Benchmark Report", summary, f"benchmark_summary_{timestamp}.md"
        )

        logger.info(
            "Benchmarking completed. Visualizations and reports saved to evaluation/reports and evaluation/plots."
        )
        return summary
