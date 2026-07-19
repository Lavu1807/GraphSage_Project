import functools
from collections.abc import Callable

from core.error_handler import ErrorHandler
from utils.logger import get_logger

logger = get_logger(__name__)


class RecoveryManager:
    """Provides graceful fallback strategies for failed pipeline components."""

    @staticmethod
    def fallback_empty_list(*args, **kwargs) -> list:
        return []

    @staticmethod
    def fallback_none(*args, **kwargs) -> None:
        return None

    @staticmethod
    def fallback_original_query(query: str, *args, **kwargs) -> list:
        return [query]


def safe_execution(stage_name: str, fallback_action: Callable = RecoveryManager.fallback_none):
    """
    Decorator that catches exceptions, logs them via ErrorHandler,
    and executes a graceful fallback strategy without crashing the app.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                module = func.__module__
                ErrorHandler.log_exception(e, module, stage_name)
                logger.warning(
                    f"[{stage_name}] Executing graceful recovery strategy: {fallback_action.__name__}"
                )
                return fallback_action(*args, **kwargs)

        return wrapper

    return decorator
