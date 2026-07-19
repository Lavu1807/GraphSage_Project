import csv
import json
import os
from typing import Any

import matplotlib.pyplot as plt


class ReportGenerator:
    """Exports benchmark results to CSV, JSON, Markdown, and generates plots."""

    def __init__(
        self, reports_dir: str = "evaluation/reports", plots_dir: str = "evaluation/plots"
    ):
        self.reports_dir = reports_dir
        self.plots_dir = plots_dir
        os.makedirs(self.reports_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)

    def export_json(self, data: dict[str, Any], filename: str) -> str:
        """Exports dict to JSON."""
        path = os.path.join(self.reports_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        return path

    def export_csv(self, rows: list[dict[str, Any]], filename: str) -> str:
        """Exports list of dicts to CSV."""
        if not rows:
            return ""
        path = os.path.join(self.reports_dir, filename)
        keys = rows[0].keys()
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def export_markdown(self, title: str, summary: dict[str, Any], filename: str) -> str:
        """Exports a simple markdown summary report."""
        path = os.path.join(self.reports_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# {title}\n\n")
            for k, v in summary.items():
                f.write(f"- **{k}**: {v}\n")
        return path

    def plot_latency_comparison(self, strategy_latencies: dict[str, float], filename: str) -> str:
        """Plots a bar chart comparing latencies."""
        path = os.path.join(self.plots_dir, filename)

        plt.figure(figsize=(10, 6))
        # Ensure we don't crash if lengths mismatch, but simple case:
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

        plt.bar(
            list(strategy_latencies.keys()),
            list(strategy_latencies.values()),
            color=colors[: len(strategy_latencies)],
        )
        plt.title("Retrieval Strategy Latency Comparison", fontsize=14)
        plt.ylabel("Average Latency (ms)", fontsize=12)
        plt.xlabel("Retrieval Strategy", fontsize=12)

        # Add values on top of bars
        for i, (strat, lat) in enumerate(strategy_latencies.items()):
            plt.text(
                i, lat + (max(strategy_latencies.values()) * 0.01), f"{lat:.2f}ms", ha="center"
            )

        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        return path
