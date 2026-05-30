# Get Prediction Tool

Return the model's prediction for a specific data instance.

## Purpose

This tool invokes the active classifier model on user-provided feature values and returns:
- Predicted label (class name)
- Confidence score (probability if available)
- Per-class probabilities (if the model supports `predict_proba`)
- Model ID that made the prediction

## When to Use

- User asks: "What does the model predict for this patient?"
- User asks: "What class will this instance be classified as?"
- User provides specific feature values and wants a prediction

## Input

```python
instance: dict  # Mapping of feature names to values
# Example: {"glucose": 148, "bmi": 33.6, "age": 50}
```

## Output

```python
{
    "predicted_label": "setosa",          # str — the predicted class
    "confidence": 0.95,                   # float | None — probability of predicted class
    "all_probabilities": {                # dict[str, float] | None — per-class probabilities
        "setosa": 0.95,
        "versicolor": 0.04,
        "virginica": 0.01
    },
    "model_id": "iris_model_001"          # str — which model made prediction
}
```

Or on error:

```python
{
    "error": "No model loaded. Please upload a .pkl classifier first."
}
```

## Error Cases

- **No model loaded**: User must upload a classifier first
- **Not a classifier**: Loaded model is a regressor or other type
- **Missing required features**: Instance lacks required feature names
- **Prediction failed**: Unexpected error during model invocation

## Implementation

- Module: `src.agent.tools.prediction.tool.py`
- Implementation: Direct scikit-learn style classifier invocation
- Dependencies: pandas, scikit-learn, langchain_core
- Test coverage: `backend/tests/agent/tools/test_prediction.py`
