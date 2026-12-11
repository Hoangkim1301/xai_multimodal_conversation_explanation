"""Generation backends: one call produces turns or a reference answer from a JSON payload."""

from __future__ import annotations

from typing import Any, Protocol

ASK = {
    "get_prediction": "wants to know what the model predicts for this record",
    "get_local_explanation": "wants to know why the model gave that prediction for this record",
    "explain_why_not": "wants to know why the model did not predict the given label",
    "explain_how_to_be_that": "wants to know what would have to change to get the given label",
    "explain_how_to_still_be_this": "wants to know what could change without changing the result",
    "get_global_explanation": "wants to know which features the model relies on overall",
    "get_model_performance": "wants to know how accurate the model is",
    "get_data_information": "wants to know about the data the model was trained on",
    "get_model_information": "wants to know what kind of model this is, strengths and limits",
    "get_output_information": "wants to know what the model's output labels mean",
    "clarify": "asks about a record but leaves some details out",
    "out_of_scope": "asks something unrelated to the model (general knowledge or chit-chat)",
}


class Backend(Protocol):
    name: str

    def turns(self, spec: dict[str, Any]) -> list[str]: ...

    def reference(self, spec: dict[str, Any]) -> str: ...
