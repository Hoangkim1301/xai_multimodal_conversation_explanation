# Get Prediction Card Layout

## Goal

Make the `get_prediction` tool card identify itself clearly and show the
instance values that produced the prediction without requiring an expansion
control.

## Design

The existing AssistantUI tool registration remains unchanged. `PredictionCard`
continues to consume the tool's `args.instance` and normalized result data.
The visible order is:

1. `get prediction` card title
2. Static input features
3. Predicted label
4. Confidence
5. Probability breakdown, when returned

The feature block uses a semantic definition list in a responsive two-column
grid. The technical `instance_id` argument is excluded because it identifies an
uploaded image rather than being a model feature. Text and tabular instance
values remain visible as supplied by the tool call.

## Error and loading behavior

Existing loading skeleton and error rendering are preserved. The static feature
block is omitted when no displayable instance fields are present.

## Verification

Run the focused frontend checks available in the repository and run
`npm run build` from `frontend/`.
