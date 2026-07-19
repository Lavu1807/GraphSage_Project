import functools
import time
from typing import Any

from utils.logging.logger import logger_manager
from utils.logging.performance_logger import performance_logger


class ExecutionTimer:
    """Context manager for timing execution blocks and logging performance."""

    def __init__(self, stage_name: str, extra: dict[str, Any] | None = None):
        self.stage_name = stage_name
        self.extra = extra
        self.start_time = 0.0

    def __enter__(self):
        performance_logger.log_pipeline_stage(self.stage_name, "STARTED")
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = time.time()
        elapsed_ms = (end_time - self.start_time) * 1000

        status = "COMPLETED" if exc_type is None else "FAILED"
        performance_logger.log_pipeline_stage(self.stage_name, status)
        performance_logger.log_execution_time(self.stage_name, elapsed_ms, self.extra)

        # We don't swallow exceptions
        return False


def log_execution(stage_name: str = None):
    """Decorator to automatically log execution time and exceptions of a function."""

    def decorator(func):
        name = stage_name or func.__name__

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = logger_manager.get_logger(func.__module__)
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                elapsed_ms = (time.time() - start_time) * 1000
                performance_logger.log_execution_time(name, elapsed_ms)
                return result
            except Exception as e:
                elapsed_ms = (time.time() - start_time) * 1000
                performance_logger.log_execution_time(name, elapsed_ms, {"error": str(e)})
                logger.error(f"Execution failed in {name}: {e}", exc_info=True)
                raise

        return wrapper

    return decorator
