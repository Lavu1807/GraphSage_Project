from plugins.manager import PluginManager
from utils.logger import get_logger

logger = get_logger(__name__)


def register_default_plugins():
    """
    Bootstraps the PluginManager by registering the default
    GraphSage implementations. This ensures complete backward
    compatibility while allowing future overrides via config.
    """
    try:
        from retrieval.hybrid_retriever import HybridRetriever

        PluginManager.register_plugin("retriever", "hybrid", HybridRetriever)

        from llm.answer_generator import AnswerGenerator

        PluginManager.register_plugin("llm", "default", AnswerGenerator)

        from feedback.feedback_manager import FeedbackManager

        PluginManager.register_plugin("feedback", "default", FeedbackManager)

        from evaluation.confidence_engine import ConfidenceEngine

        PluginManager.register_plugin("evaluator", "confidence", ConfidenceEngine)

        logger.info("Successfully bootstrapped default plugins.")
    except Exception as e:
        logger.error(f"Failed to bootstrap default plugins: {e}")
