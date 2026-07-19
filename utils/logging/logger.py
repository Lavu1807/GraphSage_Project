import contextvars
import logging
import os
from logging.handlers import RotatingFileHandler

from utils.logging.log_formatter import JSONFormatter, StructuredFormatter

# Thread-safe / async-safe correlation ID
execution_id_var = contextvars.ContextVar("execution_id", default="GLOBAL")


class ExecutionIDFilter(logging.Filter):
    """Injects the current execution_id into every log record."""

    def filter(self, record):
        record.execution_id = execution_id_var.get()
        return True


class LoggerManager:
    """Centralized enterprise-grade logging framework."""

    _instance = None
    _configured = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def configure(self, log_dir: str = "logs", log_level: str = "INFO"):
        """Configures root loggers and handlers."""
        if self._configured:
            return

        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.level = getattr(logging, log_level.upper(), logging.INFO)

        # Root logger setup
        root = logging.getLogger()
        root.setLevel(self.level)
        root.handlers = []  # Clear existing to avoid duplicates

        self.configure_console_logger(root)
        self.configure_rotating_logs(root, "application.log", logging.INFO)
        self.configure_rotating_logs(root, "errors.log", logging.ERROR)

        # Dedicated performance logger
        perf_logger = logging.getLogger("performance")
        perf_logger.setLevel(logging.INFO)
        perf_logger.propagate = False
        self.configure_rotating_logs(perf_logger, "performance.log", logging.INFO)

        # Dedicated retrieval logger
        ret_logger = logging.getLogger("retrieval")
        ret_logger.setLevel(logging.INFO)
        ret_logger.propagate = False
        self.configure_rotating_logs(ret_logger, "retrieval.log", logging.INFO)

        self._configured = True

    def configure_console_logger(self, logger_obj):
        console = logging.StreamHandler()
        console.setFormatter(StructuredFormatter())
        console.addFilter(ExecutionIDFilter())
        logger_obj.addHandler(console)

    def configure_rotating_logs(self, logger_obj, filename: str, level: int):
        path = os.path.join(self.log_dir, filename)
        handler = RotatingFileHandler(path, maxBytes=10 * 1024 * 1024, backupCount=5)
        handler.setLevel(level)
        handler.setFormatter(JSONFormatter())
        handler.addFilter(ExecutionIDFilter())
        logger_obj.addHandler(handler)

    def get_logger(self, name: str) -> logging.Logger:
        if not self._configured:
            # Fallback safe initialization
            self.configure()
        return logging.getLogger(name)


def set_execution_id(exec_id: str):
    """Sets the correlation ID for the current request context."""
    execution_id_var.set(exec_id)


logger_manager = LoggerManager()
