"""XAI backend — framework-pure explainability methods.

Zero LangGraph / FastAPI imports. Importable from pytest or Jupyter.
"""

from src.xai.base import ExplainerBase
from src.xai.counterfactual import CounterfactualExplainer
from src.xai.performance import compute_performance
from src.xai.tabular import TabularExplainer

__all__ = [
    "ExplainerBase",
    "TabularExplainer",
    "CounterfactualExplainer",
    "compute_performance",
]
