import traceback
from typing import Any

from core.exceptions import GraphSageError
from utils.logger import get_logger

logger = get_logger(__name__)


class ErrorHandler:
    """Centralized error handling component."""

    @staticmethod
    def classify_exception(exc: Exception) -> str:
        """Determines the severity of the exception."""
        if isinstance(exc, GraphSageError):
            return (
                "WARNING"
                if "Retrieval" in str(type(exc)) or "Verification" in str(type(exc))
                else "ERROR"
            )
        return "CRITICAL"

    @staticmethod
    def generate_user_message(exc: Exception) -> str:
        """Generates a safe user-facing message."""
        if isinstance(exc, GraphSageError):
            return f"The system encountered an issue: {str(exc)}"
        return "An unexpected critical error occurred. Please contact an administrator."

    @staticmethod
    def generate_debug_report(
        exc: Exception, module: str, stage: str, exec_id: str
    ) -> dict[str, Any]:
        """Generates a structured dictionary for debugging."""
        return {
            "execution_id": exec_id,
            "module": module,
            "pipeline_stage": stage,
            "severity": ErrorHandler.classify_exception(exc),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "stack_trace": traceback.format_exc(),
        }

    @staticmethod
    def log_exception(
        exc: Exception, module: str = "Unknown", stage: str = "Unknown", exec_id: str = "GLOBAL"
    ):
        """Logs the structured error report using the enterprise logger."""
        report = ErrorHandler.generate_debug_report(exc, module, stage, exec_id)
        msg = f"[{stage}] {report['error_type']}: {report['error_message']}"

        if report["severity"] == "WARNING":
            logger.warning(msg, extra={"error_report": report}, exc_info=True)
        elif report["severity"] == "ERROR":
            logger.error(msg, extra={"error_report": report}, exc_info=True)
        else:
            logger.critical(msg, extra={"error_report": report}, exc_info=True)
