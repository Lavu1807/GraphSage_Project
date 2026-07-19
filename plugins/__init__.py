from plugins.defaults import register_default_plugins
from plugins.manager import PluginManager

# Automatically bootstrap when the plugins package is imported
register_default_plugins()
