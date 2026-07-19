from typing import Any

from utils.logger import get_logger

logger = get_logger(__name__)


class PluginManager:
    """Centralized registry for hot-swapping GraphSage components."""

    _registry: dict[str, dict[str, type]] = {
        "embedding": {},
        "retriever": {},
        "llm": {},
        "graph": {},
        "evaluator": {},
        "feedback": {},
    }

    @classmethod
    def register_plugin(cls, category: str, name: str, plugin_class: type):
        """Registers a plugin class under a specific category."""
        if category not in cls._registry:
            raise ValueError(f"Unknown plugin category: '{category}'")

        cls._registry[category][name] = plugin_class
        logger.info(f"Registered plugin '{name}' into category '{category}'")

    @classmethod
    def load_plugin(cls, category: str, name: str, **kwargs) -> Any:
        """Instantiates and returns a requested plugin with kwargs."""
        if category not in cls._registry or name not in cls._registry[category]:
            raise ValueError(f"Plugin '{name}' not found in category '{category}'")

        plugin_class = cls._registry[category][name]
        logger.info(f"Loading plugin '{name}' ({plugin_class.__name__})")
        return plugin_class(**kwargs)

    @classmethod
    def list_plugins(cls, category: str = None) -> dict[str, Any]:
        """Returns all registered plugins, or filtered by category."""
        if category:
            return cls._registry.get(category, {})
        return cls._registry
