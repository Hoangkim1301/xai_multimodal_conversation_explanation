# Groundedness

## Criterion
Every factual claim in the answer about a model, prediction, explanation or number is supported by the tool results shown.

## Ignore
- Wording, style and length.
- Any image content (never provided to you).
- Claims about general XAI concepts that the tool results neither support nor contradict.

## Examples
1. Question: Why did the model predict high risk for age 58? Tool results: `{"prediction": "high", "top_features": {"age": 0.42, "blood_pressure": 0.31}}`. Answer: "Age is the strongest factor pushing the prediction toward high risk, followed by blood pressure." Verdict: `true`. Reason: Both attributions match the feature weights in the tool result.
2. Question: Why did the model predict high risk for age 58? Tool results: `{"prediction": "high", "top_features": {"age": 0.42, "blood_pressure": 0.31}}`. Answer: "The model predicted high risk mainly because of cholesterol." Verdict: `false`. Reason: Cholesterol is not among the features the tool result names.
3. Question: What can this model do? Tool results: (empty — no tool was called). Answer: "It handles tabular diabetes data." Verdict: `unknown`. Reason: Without tool results there is no basis to confirm or refute the claim.

## Output
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Use `unknown` when the tool results do not contain enough information to decide.
