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
- Claims that may come from model metadata not shown to you (feature names, model details beyond the tool results) — treat them as unverifiable, not as unsupported.
- Unquantified informal characterizations ("small", "simple", "modest") that the tool result does not contradict, and encodings implied by the question's own phrasing (for example a smoker column the user passes as 0/1).
- Answers whose only factual claims are general world knowledge rather than claims about the model, prediction, explanation or numbers (nothing in scope to judge).

## Examples
1. Question: Why did the model predict high risk for age 58? Tool results: `{"prediction": "high", "top_features": {"age": 0.42, "blood_pressure": 0.31}}`. Answer: "Age is the strongest factor pushing the prediction toward high risk, followed by blood pressure." Verdict: `true`. Reason: Both attributions match the feature weights in the tool result.
2. Question: Why did the model predict high risk for age 58? Tool results: `{"prediction": "high", "top_features": {"age": 0.42, "blood_pressure": 0.31}}`. Answer: "The model predicted high risk mainly because of cholesterol." Verdict: `false`. Reason: Cholesterol is a specific claim the tool results plainly do not contain.
3. Question: What can this model do? Tool results: (empty — no tool was called). Answer: "It handles tabular diabetes data." Verdict: `unknown`. Reason: Without tool results there is no basis to confirm or refute the claim.

## Output
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Start your reply with the verdict word. Return `true` when every factual claim in the answer is supported by the tool results, including faithful paraphrases and informal characterizations the tool result does not contradict — and when the answer's only factual claims are general world knowledge (nothing in scope to judge). Return `false` when you can point to a specific factual claim that the tool results contradict — including answers that misrepresent what the shown numbers mean (deriving a direction of effect from unsigned |SHAP| magnitudes, claiming one factor outweighed another when the shown values are equal, or stating that a feature's value "aligns with" or "supports" the prediction when the shown SHAP value for that feature is 0.0). Return `unknown` when the tool results are missing or too incomplete to judge, or when an unsupported-looking claim may come from model metadata not shown to you (feature names, model details) — in that case it is unverifiable, not wrong.
