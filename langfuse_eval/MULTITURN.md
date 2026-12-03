# Multi-turn benchmark (341 scenarios)

Built on 2026-12-02 from the 301 original scenarios plus the lay-user seed
(`seed/SIMXAI_lay_user_conversations.txt`). Originals are untouched; every new scenario is a new
file with a new id. Nothing here has been pushed to Langfuse or run as a benchmark yet.

Suite manifests hold only the new cases (the push check requires a case's `metadata.suite` to match
its manifest); the 65 unchanged cases stay in their original suites. To run the whole benchmark use
`multiturn_benchmark_ids.txt` (341 ids).

| Group | Cases | What it is |
|---|---|---|
| `multiturn-prefill` (new) | 138 | >=5 user turns. History is real qwen-3.8-27b output (replayed on the live agent, real tool results) frozen as `input.prefill`; only the last turn runs. |
| `self-correction` (original suite) | 12 | Original planted-history cases, 2 user turns; count toward the 150 prefill. |
| `multiturn-live` (new) | 138 | >=5 user turns, no prefill, every turn runs and has its own expectation (`turn_index`). |
| original multi-turn, >=5 turns | 9 | Unchanged; count toward the 147 live. |
| original single-turn | 44 | Unchanged controls. |

Totals: 150 prefill + 147 live + 44 single = 341.

## Where the cases come from

- **Prefill (150):** 98+6 converted single-turn cases (`pf-<orig id>`, 4-5 warm-up turns on the same
  model, original question and expectation unchanged as the live turn), 10 ambiguity cases
  (`amb-*-ambig`, two earlier records, live turn names neither, agent must ask), 17 lay conversations
  (`lay-*`, including the hand-built 701 and 704), 7 deep seeds (`deep-*`), 12 self-correction.
- **Live (147):** 82 short cases extended to 5-6 turns (`lv-<orig id>`), 50 chains built from
  single-turn cases (`lv-<orig id>`), 6 image lay conversations (image uploads cannot be prefilled),
  `live-ext-whatif-ask-adult-income-801` and the 9 existing >=5-turn cases.
- **Single (44):** clarification, multi-model, adversarial, out-of-scope cases kept as they were.

## Expectations

- Converted and extended cases reuse the original expectations; appended turns add one required tool
  (`get_data_information`, `get_model_information`, ...) or a context question (answer only) per turn.
- Lay and ambiguity cases: expectations written from model ground truth and the question, never from
  an agent reply (rubrics in `seed/lay_rubrics.md` and `seed/rubrics.md`). Limits questions rely on the LLM judges,
  because no tool is required.
- Warm-up histories avoid the tool the live turn needs, so the answer is never already in context.

## Known limits

- All histories are qwen's. Running another model tests how it continues a conversation, not
  how it would have written it.
- The 12 self-correction cases have 2 user turns.
- Image lay conversations (16-21) are live, not prefill.
