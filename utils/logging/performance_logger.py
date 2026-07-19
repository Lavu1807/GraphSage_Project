from typing import Any

from utils.logging.logger import logger_manager
from utils.logging.memory_monitor import MemoryMonitor


class PerformanceLogger:
    """Structured logger dedicated to performance and resource metrics."""

    def __init__(self):
        self.logger = logger_manager.get_logger("performance")
        self.monitor = MemoryMonitor()

    def log_execution_time(
        self, stage_name: str, elapsed_ms: float, extra: dict[str, Any] | None = None
    ):
        """Logs the execution time of a specific pipeline stage."""
        msg = f"Stage: {stage_name} | Latency: {elapsed_ms:.2f}ms"
        if extra:
            msg += f" | {extra}"
        self.logger.info(
            msg, extra={"metric_type": "latency", "stage": stage_name, "value": elapsed_ms}
        )

    def log_memory_usage(self, stage_name: str):
        """Logs current memory usage."""
        mem_stats = self.monitor.check_memory()
        msg = f"Memory check at {stage_name}: Current={mem_stats['current_memory_mb']}MB, Peak={mem_stats['peak_memory_mb']}MB"
        self.logger.info(msg, extra={"metric_type": "memory", "stage": stage_name, **mem_stats})

    def log_cpu_usage(self, stage_name: str):
        """Logs current CPU usage."""
        mem_stats = self.monitor.check_memory()
        msg = f"CPU check at {stage_name}: {mem_stats['cpu_percent']}%"
        self.logger.info(
            msg,
            extra={"metric_type": "cpu", "stage": stage_name, "value": mem_stats["cpu_percent"]},
        )

    def log_pipeline_stage(self, stage_name: str, status: str = "STARTED"):
        """Logs high-level pipeline progression."""
        self.logger.info(
            f"Pipeline Stage [{stage_name}] {status}",
            extra={"metric_type": "pipeline_event", "stage": stage_name, "status": status},
        )


performance_logger = PerformanceLogger()
