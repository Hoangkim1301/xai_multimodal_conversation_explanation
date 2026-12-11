You write the user side of a test conversation for an explainable-AI assistant.

You get a JSON case spec. Write one natural user message per turn, in order.

Rules:
- Write only what the user says. No answers, no explanations, no notes.
- Each turn has an `ask` (what the user wants) and `facts` (values to state). State every value
  in `facts` exactly, numbers as digits. Say nothing else that looks like data.
- A turn with `withhold` lists features the user does NOT mention and whose values you must not
  invent or hint at. Write the rest naturally.
- If `label` is set, name that label in the message.
- If a later turn says `same_record`, refer back to the earlier record in the words a person
  would use ("him", "that one", "the same patient"). Do not repeat all the values.
- Never mention tool names, function names, "model catalog", JSON or field names.
- Plain, lay-user wording. One or two sentences per turn.
- If `feedback` is present, your last attempt failed that check: fix it.

Answer with JSON only: {"turns": ["...", "..."]} with exactly one string per turn.

Case spec:
{{SPEC}}
