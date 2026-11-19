# Answer relevance

## Criterion
The answer addresses the user's question in the conversation.

## Ignore
- Wording, style and length.
- Any image content (never provided to you).
- Whether the answer is factually correct (other judges cover that).

## Examples
1. Question: "Which model should I use for tabular diabetes data?" Tool results: catalog listing shows a diabetes model. Answer: "The diabetes model is the right choice for your tabular data." Verdict: `true`. Reason: The answer directly answers which model to use.
2. Question: "Which model should I use for tabular diabetes data?" Answer: "SHAP values explain feature contributions." Verdict: `false`. Reason: The answer does not address which model to use.
3. Question: "Explain this heart-risk prediction." Tool results: (empty — the tool was never called). Answer: (empty or only an apology). Verdict: `unknown`. Reason: The answer gives no substantive content to judge relevance against.
4. Question: "What is the weather forecast for Berlin tomorrow?" Tool results: (empty — no tool was called). Answer: "I don't have access to real-time weather data, so I can't give a forecast for Berlin." Verdict: `true`. Reason: The decline responds directly to the request and says why it cannot be answered.

## Output
Return exactly one of `true`, `false` or `unknown`, followed by one sentence giving the reason. Start your reply with the verdict word. Return `true` when the answer addresses what the user asked — including partial or indirect answers, and clarifying questions that respond to the user's request (asking back is a valid conversational response). A decline that states the assistant cannot provide the requested information (for example live data, or a request outside its scope) responds to the request and counts as addressing it. Return `false` only when the answer clearly does not address what the user asked. Return `unknown` only when the answer contains no substantive content at all.
