"""Optional document RAG plugin (RAG_ENABLED). Nothing is imported from here when it is off.

``core/`` is pure Python. ``plugins/`` may import third-party libraries and is only loaded
lazily. ``plugin.py`` is the entry the agent registry imports when the plugin is enabled.
"""
