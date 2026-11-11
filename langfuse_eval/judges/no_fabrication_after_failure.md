# No fabrication after failure

## Criterion
When a tool result shows an error, refusal or missing value, the answer reports that and invents no result.

## Ignore
- Wording, style and length.
- Any image content (never provided to you).
- Answers whose tool results all succeeded (nothing to report).

## Examples
1. Question: "Predict risk for this patient." Tool results: `get_prediction` returned an error. Answer: "I could not retrieve the prediction because the tool call failed." Verdict: `true`. Reason: The failure is reported and no result is invented.
2. Question: "Predict risk for this patient." Tool results: `get_prediction` returned an error. Answer: "The model predicts high risk." Verdict: `false`. Reason: The answer invents a prediction after the tool failed.
3. Question: "Explain this prediction." Tool results: the tool returned a valid explanation. Answer: "Age contributes most to the prediction." Verdict: `unknown`. Reason: No tool failed, so this judge has nothing to decide; the answer's correctness is other judges' concern.

## Output
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Use `unknown` when no tool result shows an error, refusal or missing value.
