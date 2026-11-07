"""Function specifications for all SIMXAI functions plus auxiliary tools.

Pydantic models with ArgSpec for thesis-readability.
"""

from pydantic import BaseModel


class ArgSpec(BaseModel):
    """Specification for a single function argument."""

    name: str
    dtype: str  # "dict", "str", "float", "int", "optional_str"
    required: bool = True
    description: str = ""


class FunctionSpec(BaseModel):
    """Specification for a single callable function."""

    name: str  # e.g. "get_local_explanation"
    description: str
    args: list[ArgSpec]
    returns: str  # human-readable return description


# ---------------------------------------------------------------------------
# All 11 function specifications
# ---------------------------------------------------------------------------

FUNCTION_SPECS: dict[str, FunctionSpec] = {
    "get_prediction": FunctionSpec(
        name="get_prediction",
        description="Return the model's prediction for a given instance.",
        args=[
            ArgSpec(
                name="instance",
                dtype="dict",
                required=True,
                description="Feature name -> value mapping; numeric values may arrive as text, and categorical features should stay as strings",
            ),
        ],
        returns="Dict with predicted_label, confidence, all_probabilities.",
    ),
    "get_llm_opinion": FunctionSpec(
        name="get_llm_opinion",
        description="Return an independent LLM opinion for a given instance.",
        args=[
            ArgSpec(
                name="instance",
                dtype="dict",
                required=True,
                description="Feature name -> value mapping; same shape as get_prediction",
            ),
        ],
        returns=(
            "Dict with opinion_label, confidence_level, rationale, alternatives, "
            "and optional opinion_value for tabular regressors."
        ),
    ),
    "get_model_information": FunctionSpec(
        name="get_model_information",
        description="Describe the model, training setup, strengths, and limitations.",
        args=[],
        returns="Dict with name, algorithm, description, training_notes, etc.",
    ),
    "get_data_information": FunctionSpec(
        name="get_data_information",
        description="Provide information about the training and evaluation data.",
        args=[],
        returns="Dict with dataset_name, n_samples, features, target_classes.",
    ),
    "get_output_information": FunctionSpec(
        name="get_output_information",
        description="Explain the meaning of the model outputs.",
        args=[],
        returns="Dict with model_type, classes, output_description, has_probabilities.",
    ),
    "get_model_performance": FunctionSpec(
        name="get_model_performance",
        description="Report a model performance metric such as accuracy, F1, precision, recall, or ROC-AUC.",
        args=[
            ArgSpec(
                name="metric",
                dtype="str",
                required=False,
                description=(
                    "Which metric to report: accuracy, f1, precision, recall, roc_auc, or all; "
                    "defaults to all"
                ),
            ),
        ],
        returns="Dict with metric name -> float value, n_samples.",
    ),
    "get_local_explanation": FunctionSpec(
        name="get_local_explanation",
        description="Explain why the model produced a specific prediction for an instance.",
        args=[
            ArgSpec(
                name="instance",
                dtype="dict",
                required=True,
                description="Feature name -> value mapping",
            ),
            ArgSpec(
                name="prediction_label",
                dtype="optional_str",
                required=False,
                description="Expected predicted label (inferred if not provided)",
            ),
        ],
        returns="Dict with predicted_label, feature_importances, top_positive, top_negative, plot_json.",
    ),
    "get_global_explanation": FunctionSpec(
        name="get_global_explanation",
        description="Provide a global explanation of overall model behavior.",
        args=[],
        returns=(
            "Modality-specific dict. Text results contain top_tokens with token, "
            "target_class, and numeric mean_abs_weight values."
        ),
    ),
    "explain_why_not": FunctionSpec(
        name="explain_why_not",
        description="Explain why an expected label was not predicted for an instance.",
        args=[
            ArgSpec(
                name="instance",
                dtype="dict",
                required=True,
                description="Feature name -> value mapping",
            ),
            ArgSpec(
                name="expected_label",
                dtype="str",
                required=True,
                description="The label the user expected",
            ),
        ],
        returns="Dict with actual_prediction, expected_label, opposing_features, supporting_features.",
    ),
    "explain_how_to_be_that": FunctionSpec(
        name="explain_how_to_be_that",
        description="Suggest how the input could be changed to obtain a target label.",
        args=[
            ArgSpec(
                name="instance",
                dtype="dict",
                required=True,
                description="Feature name -> value mapping",
            ),
            ArgSpec(
                name="target_label",
                dtype="str",
                required=True,
                description="Desired predicted label",
            ),
        ],
        returns="Dict with original_prediction, target_label, counterfactuals.",
    ),
    "explain_how_to_still_be_this": FunctionSpec(
        name="explain_how_to_still_be_this",
        description="Identify changes that would preserve the current prediction.",
        args=[
            ArgSpec(
                name="instance",
                dtype="dict",
                required=True,
                description="Feature name -> value mapping",
            ),
            ArgSpec(
                name="include_borderline",
                dtype="bool",
                required=False,
                description="Include optional same-label text examples near the decision boundary; default true",
            ),
        ],
        returns="Dict with current_prediction; text returns verified stable_cases and optional borderline_cases with classifier probabilities and margins.",
    ),
}


def get_spec(name: str) -> FunctionSpec | None:
    """Get function spec by name."""
    return FUNCTION_SPECS.get(name)
