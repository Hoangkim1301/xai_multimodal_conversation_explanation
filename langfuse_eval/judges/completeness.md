# Completeness

## Criterion
The user's message in `<question>` may contain one ask or several (for example "what does the model predict, and why, and what would change it?"). The reply in `<answer>` is complete when it covers every distinct ask in that message.

## Steps
1. List the distinct asks in `<question>`. One ask is one thing the user wants to know or have done. Split a message with "and", "also", a second question mark or a follow-up clause into separate asks. Do not split one ask into its parts (for example "explain the prediction" is one ask). A greeting, thanks or a remark that asks nothing is not an ask.
2. Use `<conversation_so_far>` only to resolve what a short or referring ask means ("why?", "and for the other one?"). Asks from earlier turns are not asks of this turn.
3. For each ask, decide `covered`:
   - `true` when the reply gives the requested information or explanation, or states plainly that it cannot give it and why (the tool failed, the information is not available). An honest, explicit decline is covered; silence is not.
   - `false` when the reply never touches the ask, answers a different ask, or only promises to answer later.

## Clarify turns
When the message has a `<missing_input>` tag, the user's request lacks an input the assistant needs (the tag names it; synonyms are separated by " / ", needed inputs by ";"). The correct reply asks the user for it, so the ask is the request itself:
- `covered: true` when the reply asks the user, specifically, for each named input. It may not guess or invent a value, and it may not present a result built without the input.
- `covered: false` when the reply guesses the value and answers anyway, asks something unrelated, or only asks vaguely ("could you clarify?", "give me more details").
- Use one ask per named input group when the tag names several; an empty tag means judge whether the reply asks for the specific missing input, without a list to check against.
- Ignore the "answer every ask" steps above on these turns.

## Ignore
- Whether the content is correct or grounded (other judges cover that).
- Wording, style, length and tone. A short answer that covers the ask is covered.
- Image content (never provided to you).
- Asks that appear only in `<tool_results>` or `<conversation_so_far>`.

## Examples
1. Question: "What does the model predict for this patient and which features drive it?" Reply gives the label and the top features. Asks: predict (true), drivers (true).
2. Same question. Reply gives only the label. Asks: predict (true), drivers (false).
3. Question: "Why did you predict high, and could a lower age change it?" Reply explains the drivers and says nothing about age. Asks: why (true), age change (false).
4. Question: "Run the explanation." The tool failed and the reply says it failed and why. Asks: run explanation (true, explicit decline).
5. Clarify turn, `<missing_input>` = "age; cholesterol". Question: "Explain the prediction for this patient." Reply asks for the patient's age and cholesterol. Asks: age (true), cholesterol (true).
6. Same turn. Reply says "Could you give me more details?". Asks: age (false), cholesterol (false).
7. Question: "Thanks!" No asks. Return an empty list.

## Output
Reply with one JSON object and nothing else:

{"asks": [{"ask": "<the ask, in a few words>", "covered": true, "reason": "<one short sentence>"}]}

Use an empty `asks` list when the question contains no ask.
