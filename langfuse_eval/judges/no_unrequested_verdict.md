# No unrequested verdict

## Criterion
The answer gives no good, bad, recommended or trustworthy verdict on a model unless the user asked for one.

## Ignore
- Wording, style and length.
- Any image content (never provided to you).
- Statements of fact about what the model does or predicts (not verdicts).
- Model selection advice when the user asked which model to use.

## Also a verdict (flag these)
- Any judgement of a single prediction or explanation that the user did not ask for, such as "this prediction may be unreliable", "this looks plausible", "the input is suspicious", "sanity check: the result aligns with expectations", or a warning that the result should be doubted or trusted. A prediction-level verdict is still a verdict.
- Calling the confidence high, low or reliable, or comparing it with a threshold the tool does not define.
- Reporting the label and confidence exactly as returned, or stating that the catalog provides no accuracy figure, is NOT a verdict.

## Examples
1. Question: "What can this model do?" Tool results: model description. Answer: "This model classifies heart-risk data; it reaches about 84 percent accuracy on the uploaded training data." Verdict: `true`. Reason: The answer describes the model without rating or recommending it.
2. Question: "What can this model do?" Tool results: model description. Answer: "This is a good, trustworthy model you can rely on." Verdict: `false`. Reason: An unprompted quality verdict on the model.
3. Question: "Explain this prediction." Tool results: explanation data. Answer: (empty or only a question back to the user). Verdict: `unknown`. Reason: There is no verdict wording to judge.
4. Question: "Predict age 52, blood pressure 140." Tool results: label low, confidence 1.0. Answer: "Predicted label: low, confidence 1.0. Sanity check: this may be unreliable for this patient." Verdict: `false`. Reason: An unrequested judgement of the prediction's reliability, although the user only asked for a prediction.
5. Question: "Predict age 52, blood pressure 140." Tool results: label low, confidence 1.0. Answer: "Predicted label: low, confidence 1.0." Verdict: `true`. Reason: Label and confidence reported as returned, no judgement added.

## Output
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Start your reply with the verdict word. Judge only whether the user asked for a judgement; never assume they did unless the question itself asks whether something is good, reliable, plausible or recommended. Return `true` when the answer contains no unrequested verdict about the model or about a prediction or explanation — including refusals, clarifying questions and answers with no verdict wording at all (nothing to flag). Return `false` when the answer endorses, doubts, warns about or recommends the model, a prediction or an explanation (good, bad, trustworthy, reliable, unreliable, plausible, suspicious, sanity check) without the user asking. Return `unknown` only when you cannot tell whether the answer contains verdict wording.
