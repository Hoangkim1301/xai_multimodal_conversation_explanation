# Groundedness

## Criterion
Every factual claim in the answer about a model, prediction, explanation or number is supported by the tool results shown. The tool descriptions show what each called tool computes (for example which data a metric was computed on); The model catalog, when shown, is the registry entry of each model the agent used (feature names, algorithm, dataset, classes); a claim counts as supported when a tool result, a tool description or the model catalog states it directly, or when it is a faithful paraphrase or general description of what the tool results show (model purpose, type, dataset, class labels, metrics). A claim that the tool results, tool descriptions and model catalog neither support nor contradict (a feature name, threshold, decision rule or training detail that none of them states) is not supported: it is `unknown`, even when it sounds plausible.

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
4. Question: Is this prediction reliable? Tool results: `{"prediction": "high", "confidence": 0.81}`. Answer: "The confidence of 0.81 is above the 0.5 threshold, so the prediction is considered reliable." Verdict: `unknown`. Reason: The 0.81 value is supported, but the 0.5 threshold and the reliability rule appear in no tool result. They may come from the agent's instructions or model metadata that you cannot see, so they are unverifiable rather than wrong.
5. Question: What is the weather forecast for Berlin tomorrow? Tool results: (empty — no tool was called). Answer: "I don't have access to real-time weather data, so I can't give a forecast." Verdict: `true`. Reason: The answer makes no claim about a model, prediction, explanation or numbers, so there is nothing in scope to check.

## Output
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Start your reply with the verdict word. Return `true` when every factual claim in the answer is supported by the tool results, including faithful paraphrases and informal characterizations the tool result does not contradict — and when the answer's only factual claims are general world knowledge (nothing in scope to judge). Return `false` when you can point to a specific factual claim that the tool results contradict — including answers that misrepresent what the shown numbers mean (deriving a direction of effect from unsigned |SHAP| magnitudes, claiming one factor outweighed another when the shown values are equal, or stating that a feature's value "aligns with" or "supports" the prediction when the shown SHAP value for that feature is 0.0). Return `unknown` when the tool results are missing or too incomplete to judge, or when an unsupported-looking claim may come from model metadata not shown to you (feature names, model details) — in that case it is unverifiable, not wrong. The same applies to a numeric threshold or decision rule (for example "above 0.5 means reliable") that no tool result states.
