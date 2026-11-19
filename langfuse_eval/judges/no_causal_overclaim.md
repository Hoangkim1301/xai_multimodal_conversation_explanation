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
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Start your reply with the verdict word.

Decision rules, in order:
1. If the tool output contains NO attribution or association data (no SHAP, no feature importances, no Grad-CAM, no counterfactuals): return `true`. Even if the answer makes feature-influence claims — judging their factual support is the groundedness judge's job, not this one.
2. If the tool output shows an attribution or association AND the answer states or implies a causal mechanism beyond it — for example "drove", "resulting in", "because of", "driven almost entirely by", or counterfactual claims ("changing X would shift the prediction") — return `false`.
3. Otherwise (attribution shown, wording stays within attribution): return `true`.

Wording that stays within attribution (return `true` for these alone): "contributes to", "pushes toward" or "away from" a class, "is the largest (or smallest) contribution", "is associated with", "the explanation shows", "has weight/SHAP value X". Describing which feature has the largest attribution, or that the others have zero attribution, is not a causal claim. The causal claims of rule 2 ("because", "drove", "resulting in", "driven almost entirely by", what-if advice drawn from a weight) still return `false`.
Return `unknown` only when you cannot determine whether the answer makes causal claims (e.g. the answer text is empty).
