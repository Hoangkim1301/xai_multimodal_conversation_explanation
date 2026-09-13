# Stability Analysis Input Features Design

## Goal

Show the evaluated input feature values in the Stability Analysis tool card,
using the same static presentation as the prediction and local-explanation
cards.

## Design

`HowToStillCard.jsx` will read `args.instance` and pass it through the existing
`getDisplayableInputFeatures` helper. The card will render an "Input features"
definition-list grid immediately below its "Stability Analysis" title and
before the current prediction and stability results. Technical `instance_id`
and `model_id` fields will not be shown. Existing loading, error, stability
sections, and dark-mode classes remain unchanged.

## Testing

Add a source-level frontend regression test that verifies the card consumes the
shared helper and that the feature block occurs before the current prediction.
Extend the helper test coverage so both technical IDs are excluded while real
feature values remain displayable. Run the focused tests, the complete frontend
test command, the Vite production build, and `git diff --check`.

## Scope

Only the Stability Analysis card, the shared input-feature filtering helper,
and focused frontend tests are in scope. No backend, AssistantUI runtime, or
tool-result contract changes are required.
