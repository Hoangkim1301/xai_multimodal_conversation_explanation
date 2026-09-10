# Text counterfactuals

The text branch of `explain_how_to_be_that` uses four separate steps:

1. spaCy recognizes named entities in the original text.
2. LIME identifies words that locally oppose the requested class. Recognized
   entity spans are never selected for masking.
3. The pretrained `uw-hai/polyjuice` model generates controlled alternatives.
4. The backend rejects candidates whose recognized entity text or type changed,
   then returns only candidates that the uploaded classifier assigns to the
   requested class.

The conversational LLM does not generate or review these candidates.

Install the XAI dependencies from `backend` and install the English NER model:

```powershell
pip install -e ".[xai]"
python -m spacy download en_core_web_sm
```

The first request downloads the Polyjuice checkpoint from Hugging Face. Set
`POLYJUICE_MODEL_PATH` to a local checkpoint directory and
`POLYJUICE_LOCAL_FILES_ONLY=true` for an offline deployment. The loaded
Polyjuice and spaCy models are cached in process.

Entity preservation is deliberately strict. The candidate must contain the
same recognized entity names (case-insensitive) and types as the source, and an
edit operation cannot touch a source token containing an entity. For example,
`India` to `Iran` is rejected even though both have the `GPE` type. The response
lists the protected entities and the number of generated candidates rejected by
this check. NER is statistical and may miss an entity; the backend reports only
that the entities recognized by the configured model were preserved.

Run the focused tests from `backend`:

```powershell
python -m pytest tests/xai/test_text_counterfactual.py `
  tests/agent/tools/test_how_to_be.py -q
```
