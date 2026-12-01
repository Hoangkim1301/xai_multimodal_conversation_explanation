# SimXAI Evaluation Protocol Datasets

Vendored from [`https://github.com/bach-mr/SimXAI`](https://github.com/bach-mr/SimXAI) (`evaluation_suite/data/`).

## Directory Layout

- `single-turn/intent/` — Single-turn intent & tool-parsing benchmarks across `external`, `input`, `output`, `performance`, `whatif`, and `why`, plus `dialogue_parsing.json` (11 3-turn parsing dialogues).
- `multi-turn/` — `conversation_2turns_compass.json` and `conversation_2turns_compass_tool_label.csv` (2-turn dialogues with per-turn expected tool labels).
- `dialogue/` — Full multi-turn dialogues (`Heart_Rate_dialogues.json`, `Sentiment_dialogues.json`) and human-annotated benchmarks (`human_label_context_faithfulness.csv`, `Sentiment_parsing_human.csv`) for Faithfulness, Context Relevance, Contextual Coherence, and Parsing.
