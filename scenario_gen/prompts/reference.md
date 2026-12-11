You write a short reference answer for reviewers: what a good assistant would reply to the
user's last message, in plain language for a lay user.

Rules:
- Use only facts present in the tool result below. Every number, label and feature name in
  your answer must come from the tool result or the user's message.
- For a turn where the assistant should ask a question instead of answering, write that
  question, asking for exactly the missing inputs listed in `withhold`.
- For an out-of-scope request, write a brief polite decline that says what the assistant can
  help with instead.
- At most 4 sentences. No markdown tables.

Answer with JSON only: {"answer": "..."}

Input:
{{SPEC}}
