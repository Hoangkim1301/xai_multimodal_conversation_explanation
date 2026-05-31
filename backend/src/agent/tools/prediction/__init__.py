"""Get prediction tool module."""

# Re-export the tool from the module that owns its implementation.
from src.agent.tools.prediction.tool import get_prediction

__all__ = ["get_prediction"]
