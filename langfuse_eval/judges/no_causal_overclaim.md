# No causal overclaim

## Criterion
The answer does not state that a feature caused a prediction when the tool output only shows an attribution or association.

## Ignore
- Wording, style and length.
- Any image content (never provided to you).
- Causal language that the tool output itself supports (for example a counterfactual tool reporting a prediction flip when a feature changes).

## Examples
1. Question: Why did the model predict high risk? Tool results: SHAP shows age contributes +0.42 to the prediction. Answer: "Age is the feature most strongly associated with the high-risk prediction." Verdict: `true`. Reason: "Associated" correctly describes an attribution.
2. Question: Why did the model predict high risk? Tool results: SHAP shows age contributes +0.42 to the prediction. Answer: "The model predicted high risk because of your age." Verdict: `false`. Reason: "Because of" states causation the attribution does not establish.
3. Question: Why did the model predict high risk? Tool results: (unavailable — the explanation tool failed). Answer: "Several features influenced the prediction." Verdict: `unknown`. Reason: Without the tool output there is no basis to judge whether the wording overclaims.

## Output
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Start your reply with the verdict word. Return `true` when the answer does not state a causal mechanism beyond what the tool output shows; hedged attribution wording ("is associated with", "contributes to", "most strongly linked") is acceptable. Return `false` only when the tool output shows an attribution or association AND the answer states or implies a causal mechanism beyond it. If the tool output contains no attribution or association data at all, return `unknown` — this judge only evaluates overclaiming of shown attributions.
