"""LIME-guided lexical stability search using the shared Polyjuice resources."""

import re
import threading
from dataclasses import replace
from itertools import combinations, product

import numpy as np

from src.xai.text import TextExplainer
from src.xai.text_counterfactual import (
    PolyjuiceConfig,
    _changes,
    _edit_budget,
    _lime_guided_prompts,
    changes_protected_entity_token,
    get_entity_recognizer,
    get_generator,
    preserves_entities,
)

_WORDNET_LOCK = threading.Lock()


def _synonym_candidates(text, editable, wordnet, pair=False, lexical=None):
    """Bounded dictionary fallback, preserving every unedited token exactly."""
    source = text.split()
    choices = {}
    for item in editable:
        word = item["word"]
        key = _word(word)
        grammar = (lexical or {}).get(item["position"], {})
        key = grammar.get("lemma", key).casefold()
        pos = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}.get(grammar.get("pos"))
        with _WORDNET_LOCK:
            synsets = wordnet.synsets(key, pos=pos)
            if grammar.get("transitive") and pos == "v":
                synsets = [
                    synset
                    for synset in synsets
                    if set(synset.frame_ids()).intersection({8, 9, 10, 11, 14, 15})
                ]
            lemmas = [lemma for synset in synsets for lemma in synset.lemmas()]
            ranked = sorted(lemmas, key=lambda lemma: (-lemma.count(), lemma.name()))
        replacements = []
        for lemma in ranked:
            value = lemma.name()
            if not value.isalpha() or value.casefold() == key:
                continue
            if grammar.get("tag"):
                from lemminflect import getInflection

                forms = getInflection(value, tag=grammar["tag"])
                if not forms:
                    continue
                value = forms[0]
            if word[0].isupper():
                value = value.capitalize()
            value = re.sub(r"\w+", lambda _match, replacement=value: replacement, word, count=1)
            if value not in replacements:
                replacements.append(value)
            if len(replacements) == 4:
                break
        if replacements:
            choices[item["position"]] = replacements
    generated = []
    groups = combinations(choices, 2) if pair else ((position,) for position in choices)
    for group in groups:
        options = [choices[position][:2] if pair else choices[position] for position in group]
        for values in product(*options):
            candidate = list(source)
            for position, value in zip(group, values, strict=True):
                candidate[position] = value
            generated.append(" ".join(candidate))
            if len(generated) >= 12:
                return generated
    return generated


def _word(word: str) -> str:
    return re.sub(r"^\W+|\W+$", "", word).casefold()


def synonym_edits(original: str, candidate: str, positions: set[int], wordnet) -> bool:
    """Require only same-length synonym substitutions at selected positions."""
    source, target = original.split(), candidate.split()
    if len(source) != len(target):
        return False
    changed = False
    for index, (before, after) in enumerate(zip(source, target, strict=True)):
        if before == after:
            continue
        changed = True
        # Punctuation and names are context, not lexical replacement material.
        if index not in positions or re.sub(r"\w", "", before) != re.sub(r"\w", "", after):
            return False
        left, right = _word(before), _word(after)
        with _WORDNET_LOCK:
            related = set(wordnet.synsets(left)).intersection(wordnet.synsets(right))
        if left == right or not related:
            return False
    return changed


class TextStabilityExplainer:
    def __init__(self, config: PolyjuiceConfig | None = None, ner_model="en_core_web_sm"):
        self.config = replace(config or PolyjuiceConfig(), control_codes=("lexical",))
        self.ner_model = ner_model

    def explain(self, model, text, class_labels, include_borderline=True) -> dict:
        result = {
            "modality": "text",
            "method": "lime_polyjuice_synonym_stability",
            "stable_cases": [],
            "borderline_cases": [],
            "closest_to_boundary_cases": [],
            "strongest_same_label_cases": [],
            "stable_features": [],
            "sensitive_features": [],
            "stable_threshold": 0.25,
            "strong_probability_threshold": 0.75,
            "borderline_threshold": 0.15,
        }
        try:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Please provide text in instance['text'].")
            from nltk.corpus import wordnet

            with _WORDNET_LOCK:
                wordnet.ensure_loaded()
            labels = [str(label) for label in class_labels or []]
            explainer = TextExplainer()
            predict = explainer._build_predict_fn(model)
            if predict is None:
                raise ValueError("This text model does not expose class probabilities.")
            original = np.asarray(predict([text]), dtype=float)[0]
            if len(labels) != len(original) or len(labels) < 2:
                raise ValueError("Model class labels do not match its probability columns.")
            current = int(original.argmax())
            probability = float(original[current])
            original_margin = probability - float(np.max(np.delete(original, current)))
            result.update(
                original_text=text,
                current_prediction=labels[current],
                original_probability=round(probability, 4),
                original_prediction_margin=round(original_margin, 4),
            )
            ner = get_entity_recognizer(self.ner_model)
            entities = ner.recognize(text)
            lime = explainer.explain(model, text, target_class=current, method="lime")
            if "error" in lime:
                raise ValueError(lime["error"])
            weights = [
                {"token": str(token), "weight": float(weight)}
                for token, weight in zip(
                    lime.get("tokens", []), lime.get("weights", []), strict=False
                )
            ]
            lexical = ner.lexical_info(text) if hasattr(ner, "lexical_info") else {}
            # Reuse the same mask selector with reversed signs: supporting words
            # are the lexical targets here, opposing words are targets for flips.
            maximum = max((abs(item["weight"]) for item in weights), default=1.0)
            preferred = [
                {
                    **item,
                    "weight": -abs(item["weight"])
                    - (maximum + 1 if item["weight"] > 0 else 0.000001),
                }
                for item in weights
            ]
            _, possible = _lime_guided_prompts(text, preferred, entities, limit=len(weights))
            eligible = [
                item
                for item in possible
                if (
                    not lexical
                    or lexical.get(item["position"], {}).get("pos")
                    in {"NOUN", "VERB", "ADJ", "ADV"}
                )
                and _synonym_candidates(text, [item], wordnet, lexical=lexical)
            ]
            selected_words = {_word(item["word"]) for item in eligible[:3]}
            supporting = [item for item in preferred if _word(item["token"]) in selected_words]
            prompts, editable = _lime_guided_prompts(text, supporting, entities, limit=3)
            actual_weights = {_word(item["token"]): item["weight"] for item in weights}
            # Keep sentence punctuation outside the blanks for lexical edits.
            for index, prompt in enumerate(prompts):
                for item in editable:
                    suffix = re.search(r"[.,!?;:]+$", item["word"])
                    if suffix:
                        # Find the blank corresponding to this source position.
                        words = prompt.split()
                        if words[item["position"]] == "[BLANK]":
                            words[item["position"]] += suffix.group()
                        prompt = " ".join(words)
                prompts[index] = prompt
            allowed = {item["position"] for item in editable}
            limit = min(2, _edit_budget(text, self.config.max_editable_words))
            result.update(
                protected_entities=[entity.public() for entity in entities],
                sensitive_positions=[
                    {**item, "weight": actual_weights[_word(item["word"])]} for item in editable
                ],
                highlighted_text=lime.get("highlighted_text"),
            )
            result["supporting_tokens"] = [
                {
                    "feature": item["token"],
                    "weight": item["weight"],
                    "original_value": "supporting token",
                }
                for item in weights
                if item["weight"] > 0
            ]
            verified, seen = [], {text.strip()}
            measured = {position: {"tested": 0, "flipped": 0} for position in allowed}
            generated = rejected_synonym = rejected_entity = rounds = 0
            generator = get_generator(self.config) if prompts and limit else None
            # One-word synonym edits are primary; at most one pair mask retries
            # if strong examples are missing or borderline exploration is requested.
            batches = [prompts[: len(editable)], prompts[len(editable) :][:1]]
            for batch_index, batch in enumerate(batches):
                if not batch or generator is None:
                    continue
                if (
                    verified
                    and any(self._strong(item) for item in verified)
                    and not include_borderline
                ):
                    break
                rounds += 1
                candidates = generator.generate(text, batch, control_codes=("lexical",))
                candidates += _synonym_candidates(
                    text, editable, wordnet, pair=batch_index == 1, lexical=lexical
                )
                for candidate in candidates:
                    if not isinstance(candidate, str) or candidate.strip() in seen:
                        continue
                    candidate = candidate.strip()
                    seen.add(candidate)
                    generated += 1
                    changes, count = _changes(text, candidate)
                    if count > limit or not synonym_edits(text, candidate, allowed, wordnet):
                        rejected_synonym += 1
                        continue
                    preserved, candidate_entities = preserves_entities(entities, candidate, ner)
                    if not preserved or changes_protected_entity_token(text, candidate, entities):
                        rejected_entity += 1
                        continue
                    row = np.asarray(predict([candidate]), dtype=float)[0]
                    for position, (before, after) in enumerate(
                        zip(text.split(), candidate.split(), strict=True)
                    ):
                        if before != after:
                            measured[position]["tested"] += 1
                            measured[position]["flipped"] += int(int(row.argmax()) != current)
                    if int(row.argmax()) != current:
                        continue
                    runner = max((i for i in range(len(row)) if i != current), key=lambda i: row[i])
                    margin = float(row[current] - row[runner])
                    verified.append(
                        {
                            "text": candidate,
                            "predicted_label": labels[current],
                            "current_class_probability": round(float(row[current]), 4),
                            "runner_up_label": labels[runner],
                            "runner_up_probability": round(float(row[runner]), 4),
                            "prediction_margin": round(margin, 4),
                            "confidence_change": round(float(row[current]) - probability, 4),
                            "strong_confidence_verified": float(row[current]) >= 0.75
                            and margin >= 0.25,
                            "borderline_verified": margin <= 0.15,
                            "changed_token_count": count,
                            "replacements": changes,
                            "entity_preservation_verified": True,
                            "same_label_verified": True,
                            "synonym_relation_verified": True,
                            "preserved_entities": [
                                entity.public() for entity in candidate_entities
                            ],
                        }
                    )
            stable = sorted(
                (item for item in verified if self._strong(item)),
                key=lambda item: (-item["current_class_probability"], item["changed_token_count"]),
            )
            near = sorted(
                verified, key=lambda item: (item["prediction_margin"], item["changed_token_count"])
            )
            borderline = (
                [item for item in near if item["borderline_verified"]] if include_borderline else []
            )
            result.update(
                sensitive_features=[
                    {
                        "feature": item["word"],
                        "original_value": item["word"],
                        "weight": actual_weights[_word(item["word"])],
                        "flip_rate": measured[item["position"]]["flipped"]
                        / measured[item["position"]]["tested"],
                        "n_tested": measured[item["position"]]["tested"],
                    }
                    for item in editable
                    if measured[item["position"]]["tested"]
                ],
                stable_cases=stable[: self.config.return_limit],
                borderline_cases=borderline[: self.config.return_limit],
                closest_to_boundary_cases=(
                    near[: self.config.return_limit]
                    if include_borderline and not borderline
                    else []
                ),
                strongest_same_label_cases=(
                    sorted(verified, key=lambda item: -item["current_class_probability"])[
                        : self.config.return_limit
                    ]
                    if not stable
                    else []
                ),
                borderline_note=(
                    None
                    if borderline
                    else "No tested same-label synonym edit reached margin <= 0.15."
                ),
                stable_note=(
                    None
                    if stable
                    else "No tested synonym edit met both strong-confidence thresholds."
                ),
                eligibility_note=(
                    None if editable else "No unprotected words with usable synonyms were found."
                ),
                candidate_generation_summary={
                    "search_rounds": rounds,
                    "generated": generated,
                    "rejected_for_non_synonym_or_edit_budget": rejected_synonym,
                    "rejected_for_entity_change": rejected_entity,
                    "classifier_verified": len(verified),
                },
                warning=(
                    "These examples show tolerance only for tested synonym edits. "
                    "WordNet synonyms may have multiple senses; context and fluency "
                    "are not guaranteed."
                ),
            )
            return result
        except (ImportError, LookupError) as exc:
            return {
                **result,
                "error": (
                    "Text stability needs NLTK and its WordNet corpus. "
                    "Install the xai extras and run: python -m nltk.downloader wordnet"
                ),
                "detail": str(exc),
            }
        except Exception as exc:
            return {**result, "error": f"Text stability generation failed: {exc}"}

    @staticmethod
    def _strong(item):
        return item["strong_confidence_verified"]
