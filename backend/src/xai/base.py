"""Abstract base for all explainers."""

from abc import ABC, abstractmethod
from typing import Any


class ExplainerBase(ABC):
    """Base class that all explainers must implement.

    Design rule: explainers never raise. Methods return dicts;
    errors are returned as {"error": "..."} strings.
    """

    @abstractmethod
    def explain(self, model: Any, instance: dict | list[dict], **kwargs) -> dict:
        """Return local explanation for one or more instances."""

    def global_explain(self, model: Any, training_data: Any, **kwargs) -> dict:
        """Return global feature importance. Optional override."""
        return {"error": "Global explanation not supported by this explainer"}

    def _check_training_data(self, training_data: Any) -> dict | None:
        """Return error dict if training_data is None/missing, else None."""
        if training_data is None:
            return {
                "error": (
                    "Training data not available. "
                    "Upload training data via POST /upload/training-data."
                )
            }
        return None
