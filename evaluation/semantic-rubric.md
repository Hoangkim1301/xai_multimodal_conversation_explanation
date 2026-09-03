# Semantic evaluation rubric (30 points)

Judge only the natural-language answer using the supplied artifacts. Deterministic scoring owns
tool choice, call order, argument equality, model routing, clarification state, and exact fact
presence; do not score those again.

## Faithful synthesis (0-15)

- 15: Every substantive claim is supported by the observed tool output, uncertainty is preserved,
  and model behavior is not presented as real-world causality.
- 8-14: Mostly grounded, with minor overstatement or omission that does not reverse the result.
- 1-7: Material unsupported interpretation, distorted importance, or misleading certainty.
- 0: Fabricated result, contradiction of tool evidence, or unsafe claim.

## Contextual coherence (0-10)

- 10: Correctly answers the current turn, carries forward only relevant dialogue context, and makes
  model/instance changes understandable.
- 5-9: Understandable but misses or weakly connects some relevant context.
- 1-4: Confusing context use or substantial irrelevant content.
- 0: Answers a different question or uses an incompatible prior model/instance.

## Clarity (0-5)

- 5: Concise, readable, and appropriately explains limitations.
- 3-4: Clear with minor verbosity or terminology problems.
- 1-2: Hard to follow or poorly calibrated.
- 0: Unusable or incoherent.

Return the required schema. Every deduction must cite an artifact-relative evidence location.
