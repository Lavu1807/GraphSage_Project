from utils.logging.logger import logger_manager


def get_logger(name: str):
    """
    Backward-compatible proxy wrapper for the centralized LoggerManager.
    Existing calls to `from utils.logger import get_logger` will naturally flow through here.
    """
    return logger_manager.get_logger(name)
