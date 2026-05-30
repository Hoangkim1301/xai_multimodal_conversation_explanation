"""DEPRECATED: compatibility bridge for old import path.

This module is maintained for backward compatibility during migration.
New code should import from src.agent.tools.prediction.tool instead.

Tool has been moved to src/agent/tools/prediction/tool.py
Use the following import instead:
    from src.agent.tools.prediction.tool import get_prediction
"""

# Re-export from new location for backward compatibility
from src.agent.tools.prediction.tool import get_prediction

__all__ = ["get_prediction"]
