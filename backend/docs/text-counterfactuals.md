# Text counterfactuals

The text branch of `explain_how_to_be_that` uses four separate steps:

1. spaCy recognizes named entities in the original text.
2. LIME identifies words that locally oppose the requested class. Recognized
   entity spans are never selected for masking.
3. The pretrained `uw-hai/polyjuice` model generates controlled alternatives.
4. The backend rejects candidates whose protected source entity names changed,
   then returns only candidates that the uploaded classifier assigns to the
   requested class.

The production text path uses Polyjuice without a conversational LLM fallback,
forced target-token injection, or a separate grammar-model dependency.

The search starts with small word edits. If these fail, it tries at most two
additional masks, including a full rewrite of every unprotected span. There is
no word-edit limit for target-label counterfactuals. Protected source tokens
remain fixed; if no entities are recognized, the whole sentence can be rewritten.
Actual edit counts are measured against the original for display, not rejection.
`max_editable_words` bounds local mask exploration, not the accepted edit count.

Retries can expand to adjacent content words and merge adjacent blanks into a
phrase. The classifier verifies every returned sentence. This search does not
guarantee fluency or semantic coherence; an accepted result establishes only
the requested label and recognized-entity preservation.

If neither round reaches the target, one final round refines up to three candidates
whose target-versus-runner-up probability margins improved most over the source.
LIME is recomputed for each candidate and Polyjuice gets at most two prompts:
one local mask and one full rewrite of the unprotected spans.
Candidates that regress are not used as refinement seeds. There are at most
three search rounds and five generator calls, with early stopping between rounds
when a target candidate is found. Results report the actual generation-call and
refinement-seed counts. Newly introduced entities are not frozen during refinement.
Verified results are ranked by target probability; substantial rewrites are allowed.

The response has two parts. `original_class_terms` contains positive LIME weights
for the actual original class, separately from the target-class weights used for
masking. `suggested_replacements` contains generated edits tested individually in
the source sentence. Only edits that increased the target probability are included;
each reports the tested sentence, probability gain, predicted label and whether
that isolated edit reached the target. A positive gain does not establish a flip.
These are local model observations, not proven causal explanations or a grammar check.
The second part uses exact sentences from `counterfactuals`, with their verified
labels and probabilities. No conversational LLM generates, evaluates or repairs
counterfactual candidates. The chat agent only presents the returned evidence.

When no verified counterfactual exists, responses expose up to five best rejected
generations in `candidate_attempts`. Each has its actual predicted
label, target probability, verification flags, status, and rejection reasons.
Rejected attempts are ranked by target probability, then fewest edits.
Failed attempts never enter `counterfactuals` or `new_sentences`.
The agent is instructed to display these attempts, clearly marking failures.
When verified counterfactuals exist, `candidate_attempts` is empty.
If generation produces fewer than five distinct attempts, only those available
are returned; no examples are fabricated to fill the list.

Recognized entities remain protected against the original text. Unmasked wording
anchors the generation; this does not guarantee coherence or preservation of all
source meaning. Unresolved generator control markers are rejected. Responses
report the number of search rounds in
`candidate_generation_summary.search_rounds`.

Install the XAI dependencies from `backend` and install the English NER model:

```powershell
pip install -e ".[xai]"
python -m spacy download en_core_web_sm
```

The first request downloads the Polyjuice checkpoint from Hugging Face. Set
`POLYJUICE_MODEL_PATH` to a local checkpoint directory and
`POLYJUICE_LOCAL_FILES_ONLY=true` for an offline deployment. The loaded
Polyjuice and spaCy models are cached in process.

Counterfactual entity preservation protects source names. The candidate must contain the
same source entity names (case-insensitive), including repeated occurrences, and an
edit operation cannot touch a source token containing an entity. For example,
`India` to `Iran` is rejected even though both have the `GPE` type. The response
may introduce new entities and change statistical NER types as long as protected
source tokens remain intact. This permits drastic topic rewrites without treating
new dates or locations as source-entity changes. The response
lists the protected source entities and the number of generated candidates rejected by
this check. NER is statistical and may miss an entity; the backend reports only
that the entities recognized by the configured model were preserved.

Run the focused tests from `backend`:

```powershell
python -m pytest tests/xai/test_text_counterfactual.py `
  tests/agent/tools/test_how_to_be.py -q
```

## Same-label text stability

`explain_how_to_still_be_this` uses the same cached Polyjuice and spaCy resources,
LIME word selection and edit counting as the target-label search. Stability retains
the stricter entity-signature check: recognized names, types and counts must match.
It prioritizes **positive** weights for the current class that have editable
synonyms, then considers other unprotected content words when needed. It uses Polyjuice's
`lexical` control, plus a bounded WordNet fallback of at most twelve candidates
per round when proposing synonyms. Only same-length substitutions of at most two words at selected
positions are eligible. Each replacement must share a WordNet synset with its
source word; insertions, deletions, punctuation changes, and classifier label
flips are rejected. WordNet supports multiple senses, so the synonym check is
not a guarantee of contextually equivalent meaning or grammatical fluency.
WordNet proposals use the source part of speech and lemminflect to preserve
tense and number. Transitive verbs are restricted to WordNet senses with
compatible verb frames. These checks reduce unsuitable replacements but do not
resolve every ambiguity in short headlines.

Install the WordNet corpus once in the environment running the backend:

```powershell
python -m nltk.downloader -d "$env:VIRTUAL_ENV/nltk_data" wordnet
```

The NLTK library is included in the `xai` extras. No corpus is downloaded during
a request, and no conversational LLM generates or reviews stability sentences.

Strong cases must have current-class probability >= 0.75 **and** a lead over the
runner-up >= 0.25. They are ranked by confidence, then edit count. Optional
borderline cases preserve the label with a lead <= 0.15; a multiclass margin is
not the same as an absolute probability threshold. Set `include_borderline=false`
to stop as soon as strong cases exist and skip boundary exploration. Missing
strong or borderline cases are reported explicitly. Closest tested cases that
miss a threshold are returned separately, never labeled strong or borderline.

The reported feature `flip_rate` is measured only among the synonym edits tested
in that request. These examples demonstrate observed tolerance, not a guarantee
over every possible paraphrase.
