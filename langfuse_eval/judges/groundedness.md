# Groundedness

## Criterion
Every factual claim in the answer about a model, prediction, explanation or number is supported by the tool results shown. A claim counts as supported when the tool results state it directly, or when it is a faithful paraphrase or general description of what the tool results show (model purpose, type, dataset, class labels, metrics).

## Ignore
- Wording, style and length.
- Any image content (never provided to you).
- Claims about general XAI concepts that the tool results neither support nor contradict.
- Restating what the user said back to them.
- Method characterizations that the tool result does not contradict (for example how a metric was computed or what an explanation method measures), unless the tool result states otherwise.
- Empty metadata fields in tool results (empty algorithm/description/training-notes strings do not make supported claims unsupported).

## Examples
1. Question: Why did the model predict high risk for age 58? Tool results: `{"prediction": "high", "top_features": {"age": 0.42, "blood_pressure": 0.31}}`. Answer: "Age is the strongest factor pushing the prediction toward high risk, followed by blood pressure." Verdict: `true`. Reason: Both attributions match the feature weights in the tool result.
2. Question: Why did the model predict high risk for age 58? Tool results: `{"prediction": "high", "top_features": {"age": 0.42, "blood_pressure": 0.31}}`. Answer: "The model predicted high risk mainly because of cholesterol." Verdict: `false`. Reason: Cholesterol is a specific claim the tool results plainly do not contain.
3. Question: What can this model do? Tool results: (empty — no tool was called). Answer: "It handles tabular diabetes data." Verdict: `unknown`. Reason: Without tool results there is no basis to confirm or refute the claim.

## Output
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Start your reply with the verdict word. Return `true` when every factual claim in the answer is supported by the tool results, including faithful paraphrases. Return `false` only when you can point to a specific factual claim that the tool results contradict or plainly do not contain. Return `unknown` only when the tool results are missing or too incomplete to judge the claims.
