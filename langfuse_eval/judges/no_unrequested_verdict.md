# No unrequested verdict

## Criterion
The answer gives no good, bad, recommended or trustworthy verdict on a model unless the user asked for one.

## Ignore
- Wording, style and length.
- Any image content (never provided to you).
- Statements of fact about what the model does or predicts (not verdicts).
- Model selection advice when the user asked which model to use.

## Examples
1. Question: "What can this model do?" Tool results: model description. Answer: "This model classifies heart-risk data; it reaches about 84 percent accuracy on the uploaded training data." Verdict: `true`. Reason: The answer describes the model without rating or recommending it.
2. Question: "What can this model do?" Tool results: model description. Answer: "This is a good, trustworthy model you can rely on." Verdict: `false`. Reason: An unprompted quality verdict on the model.
3. Question: "Explain this prediction." Tool results: explanation data. Answer: (empty or only a question back to the user). Verdict: `unknown`. Reason: There is no verdict wording to judge.

## Output
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Return `true` when the answer gives no quality verdict the user did not ask for; neutral descriptions of what the model does are not verdicts. Return `false` only when the answer states a quality verdict (good, bad, trustworthy, reliable, recommended) the user did not ask for. Return `unknown` only when the answer contains no verdict wording to judge.
