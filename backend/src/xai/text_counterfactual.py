"""LIME-guided Polyjuice counterfactuals with exact entity preservation."""

from __future__ import annotations

import re
import threading
from collections import Counter
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from src.xai.text import TextExplainer


class TextCounterfactualError(RuntimeError):
    """Raised when a verified text counterfactual cannot be attempted safely."""


@dataclass(frozen=True)
class Entity:
    text: str
    label: str
    start: int
    end: int

    def public(self) -> dict:
        return {
            "text": self.text,
            "type": self.label,
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class PolyjuiceConfig:
    model_path: str = "uw-hai/polyjuice"
    device: str = "cpu"
    local_files_only: bool = False
    max_input_tokens: int = 384
    candidates_per_prompt: int = 2
    return_limit: int = 3
    max_editable_words: int = 6
    control_codes: tuple[str, ...] = ("lexical", "resemantic", "negation", "insert", "delete")


class SpacyEntityRecognizer:
    """Lazy spaCy NER wrapper with an explicit model requirement."""

    def __init__(self, model_name: str):
        try:
            import spacy
        except ImportError as exc:
            raise TextCounterfactualError(
                "spaCy is required for named-entity preservation."
            ) from exc
        try:
            self._nlp = spacy.load(model_name)
        except OSError as exc:
            raise TextCounterfactualError(
                f"spaCy NER model '{model_name}' is not installed. "
                f"Install it with: python -m spacy download {model_name}"
            ) from exc

    def recognize(self, text: str) -> list[Entity]:
        return [
            Entity(ent.text, ent.label_, ent.start_char, ent.end_char)
            for ent in self._nlp(text).ents
        ]

    def lexical_info(self, text: str) -> dict[int, dict]:
        """Match grammar tags to the same whitespace positions used for edits."""
        doc = self._nlp(text)
        info = {}
        for position, (_, start, end) in enumerate(_word_spans(text)):
            token = next(
                (
                    token
                    for token in doc
                    if token.idx >= start and token.idx < end and token.is_alpha
                ),
                None,
            )
            if token is not None:
                info[position] = {
                    "lemma": token.lemma_,
                    "pos": token.pos_,
                    "tag": token.tag_,
                    "transitive": any(child.dep_ in {"dobj", "obj"} for child in token.children),
                }
        return info


class PolyjuiceGenerator:
    """Small adapter around the published ``uw-hai/polyjuice`` checkpoint."""

    CONTROL_CODES = ("lexical", "resemantic", "negation", "insert", "delete")

    def __init__(self, config: PolyjuiceConfig):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise TextCounterfactualError(
                "PyTorch and Transformers are required for Polyjuice generation."
            ) from exc

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_path, local_files_only=config.local_files_only
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_path, local_files_only=config.local_files_only
        )
        if config.device != "cpu":
            self.model.to(config.device)
        self.model.eval()
        self._torch = torch

    def generate(
        self,
        original: str,
        blanked_sentences: list[str],
        control_codes: tuple[str, ...] | None = None,
    ) -> list[str]:
        generated: list[str] = []
        prompts = blanked_sentences or [original]
        for blanked in prompts:
            for control in control_codes or self.config.control_codes:
                prompt = f"{original} <|perturb|> [{control}] {blanked} [SEP]"
                encoded = self.tokenizer(prompt, return_tensors="pt")
                if int(encoded["input_ids"].shape[-1]) > self.config.max_input_tokens:
                    raise TextCounterfactualError(
                        "The text is too long for the configured Polyjuice input limit."
                    )
                encoded = {key: value.to(self.config.device) for key, value in encoded.items()}
                with self._torch.no_grad():
                    output_ids = self.model.generate(
                        **encoded,
                        max_new_tokens=64,
                        do_sample=True,
                        top_p=0.9,
                        temperature=1.0,
                        num_return_sequences=self.config.candidates_per_prompt,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                prompt_length = int(encoded["input_ids"].shape[-1])
                for row in output_ids:
                    completion = self.tokenizer.decode(
                        row[prompt_length:], skip_special_tokens=True
                    ).strip()
                    completion = completion.split("[SEP]", 1)[0].strip()
                    candidate = decode_polyjuice_blanks(blanked, completion)
                    if candidate and not any(
                        marker in candidate for marker in ("[ANSWER", "[SEP", "[BLANK", "<|perturb")
                    ):
                        generated.append(candidate)
        return list(dict.fromkeys(generated))


_RESOURCE_LOCK = threading.Lock()
_NER_CACHE: dict[str, SpacyEntityRecognizer] = {}
_GENERATOR_CACHE: dict[PolyjuiceConfig, PolyjuiceGenerator] = {}


def get_entity_recognizer(model_name: str) -> SpacyEntityRecognizer:
    with _RESOURCE_LOCK:
        if model_name not in _NER_CACHE:
            _NER_CACHE[model_name] = SpacyEntityRecognizer(model_name)
        return _NER_CACHE[model_name]


def get_generator(config: PolyjuiceConfig) -> PolyjuiceGenerator:
    # Control selection is per call, not a reason to load a second checkpoint.
    config = replace(config, control_codes=PolyjuiceGenerator.CONTROL_CODES)
    with _RESOURCE_LOCK:
        if config not in _GENERATOR_CACHE:
            _GENERATOR_CACHE[config] = PolyjuiceGenerator(config)
        return _GENERATOR_CACHE[config]


def _word_spans(text: str) -> list[tuple[str, int, int]]:
    return [(match.group(), match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def decode_polyjuice_blanks(blanked: str, completion: str) -> str:
    """Insert Polyjuice ``[ANSWER]``-delimited fills into ``[BLANK]`` spans."""
    blank_count = blanked.count("[BLANK]")
    if blank_count == 0:
        return completion.strip()
    if "[ANSWER]" not in completion:
        return ""
    # Every fill must end with [ANSWER]. A truncated final fill is not a
    # complete reconstruction, and extra fills do not match the template.
    fills = completion.split("[ANSWER]")[:-1]
    if len(fills) != blank_count:
        return ""
    candidate = blanked
    for fill in fills:
        value = fill.strip()
        if value == "EMPTY":
            value = ""
        candidate = candidate.replace("[BLANK]", value, 1)
    if "[BLANK]" in candidate:
        return ""
    candidate = re.sub(r"\s+", " ", candidate).strip()
    candidate = re.sub(r"\s+([.,!?;:])", r"\1", candidate)
    candidate = re.sub(r"\s+('s\b)", r"\1", candidate)
    return candidate


def _overlaps_entity(start: int, end: int, entities: list[Entity]) -> bool:
    return any(start < entity.end and end > entity.start for entity in entities)


def _lime_guided_prompts(
    text: str, token_weights: list[dict], entities: list[Entity], limit: int = 3
) -> tuple[list[str], list[dict]]:
    """Mask target-opposing LIME tokens without touching named entities."""
    spans = _word_spans(text)
    prompts: list[str] = []
    editable: list[dict] = []
    used: set[int] = set()
    opposing = sorted(
        (item for item in token_weights if float(item["weight"]) < 0),
        key=lambda item: float(item["weight"]),
    )
    for item in opposing:
        wanted = re.sub(r"^\W+|\W+$", "", str(item["token"])).casefold()
        if not wanted:
            continue
        for index, (word, start, end) in enumerate(spans):
            normalized = re.sub(r"^\W+|\W+$", "", word).casefold()
            if index in used or normalized != wanted or _overlaps_entity(start, end, entities):
                continue
            suffix = re.search(r"[.,!?;:]+$", word)
            blank = "[BLANK]" + (suffix.group() if suffix else "")
            prompt = text[:start] + blank + text[end:]
            prompts.append(prompt)
            editable.append({"position": index, "word": word, "weight": float(item["weight"])})
            used.add(index)
            break
        if len(prompts) >= limit:
            break
    # Multiword masks give Polyjuice room to change a short phrase when no
    # single-token edit can cross the classifier boundary.
    for width in range(2, len(editable) + 1):
        masked = text
        selected_spans = []
        for item in editable[:width]:
            _, start, end = spans[item["position"]]
            selected_spans.append((start, end))
        for start, end in sorted(selected_spans, reverse=True):
            suffix = re.search(r"[.,!?;:]+$", text[start:end])
            blank = "[BLANK]" + (suffix.group() if suffix else "")
            masked = masked[:start] + blank + masked[end:]
        prompts.append(masked)
    return list(dict.fromkeys(prompts)), editable


def _entity_signature(entities: list[Entity]) -> Counter:
    return Counter((entity.text.casefold(), entity.label) for entity in entities)


def _unprotected_prompt(text: str, entities: list[Entity]) -> str:
    """Allow complete phrase rewrites between protected source tokens."""
    spans = _word_spans(text)
    masked = text
    for _, start, end in reversed(spans):
        if not _overlaps_entity(start, end, entities):
            masked = masked[:start] + "[BLANK]" + masked[end:]
    return re.sub(r"\[BLANK\](?:\s+\[BLANK\])+", "[BLANK]", masked)


def preserves_entities(
    original_entities: list[Entity], candidate: str, recognizer: Any
) -> tuple[bool, list[Entity]]:
    """Require the exact same recognized entity texts and types in a candidate."""
    candidate_entities = recognizer.recognize(candidate)
    if _entity_signature(candidate_entities) != _entity_signature(original_entities):
        return False, candidate_entities
    # Case-only changes are harmless, but the same entity name must remain present.
    candidate_folded = candidate.casefold()
    for entity in original_entities:
        if candidate_folded.count(entity.text.casefold()) < sum(
            1 for item in original_entities if item.text.casefold() == entity.text.casefold()
        ):
            return False, candidate_entities
    return True, candidate_entities


def changes_protected_entity_token(original: str, candidate: str, entities: list[Entity]) -> bool:
    """Reject any edit operation that touches a source token containing an entity."""
    source_spans = _word_spans(original)
    protected_positions = {
        index
        for index, (_, start, end) in enumerate(source_spans)
        if _overlaps_entity(start, end, entities)
    }
    if not protected_positions:
        return False
    left = [word for word, _, _ in source_spans]
    right = candidate.split()
    for operation, i1, i2, _, _ in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if operation != "equal" and protected_positions.intersection(range(i1, i2)):
            return True
    return False


def _preserves_counterfactual_entities(
    original: str,
    entities: list[Entity],
    candidate: str,
    recognizer: Any,
) -> tuple[bool, list[Entity]]:
    """Keep source entity names; new entities and changed NER types are allowed.

    Rewriting the surrounding topic can change a statistical NER prediction.
    That is not evidence that a protected name was edited. Same-label stability
    retains its separate, stricter entity-signature check.
    """
    candidate_entities = recognizer.recognize(candidate)
    required = Counter(entity.text.casefold() for entity in entities)
    for name, count in required.items():
        matches = re.findall(r"(?<!\w)" + re.escape(name) + r"(?!\w)", candidate.casefold())
        if len(matches) < count:
            return False, candidate_entities
    return not changes_protected_entity_token(original, candidate, entities), candidate_entities


def _changes(original: str, candidate: str) -> tuple[list[dict], int]:
    left, right = original.split(), candidate.split()
    changes: list[dict] = []
    count = 0
    for operation, i1, i2, j1, j2 in SequenceMatcher(
        None, left, right, autojunk=False
    ).get_opcodes():
        if operation == "equal":
            continue
        count += max(i2 - i1, j2 - j1)
        changes.append(
            {
                "operation": operation,
                "position": i1,
                "original": " ".join(left[i1:i2]),
                "replacement": " ".join(right[j1:j2]),
            }
        )
    return changes, count


def _edit_budget(text: str, maximum: int) -> int:
    """Let short inputs change four words while retaining a source anchor."""
    count = len(text.split())
    return max(0, min(maximum, count - 1, max(4, count // 2)))


def _replacement_guidance(
    text, candidates, entities, recognizer, predict, labels, target, original_scores
):
    """Test generated edits individually; never infer that each edit flips the label."""
    trials = []
    seen = set()
    source = text.split()
    for candidate, _ in candidates:
        edits, _ = _changes(text, candidate)
        for edit in edits:
            key = (edit["position"], edit["original"], edit["replacement"])
            if key in seen:
                continue
            seen.add(key)
            position = edit["position"]
            removed = len(edit["original"].split())
            changed = " ".join(
                source[:position] + edit["replacement"].split() + source[position + removed :]
            )
            preserved, _ = _preserves_counterfactual_entities(text, entities, changed, recognizer)
            if preserved:
                trials.append((edit, changed))
    if not trials:
        return []
    scores = np.asarray(predict([trial for _, trial in trials]), dtype=float)
    suggestions = []
    for (edit, trial), row in zip(trials, scores, strict=True):
        gain = float(row[target] - original_scores[target])
        if gain <= 0:
            continue
        suggestions.append(
            {
                **edit,
                "tested_text": trial,
                "predicted_label": labels[int(row.argmax())],
                "target_probability": round(float(row[target]), 4),
                "confidence_gain": round(gain, 4),
                "target_class_verified": bool(int(row.argmax()) == target),
                "evidence": "classifier_tested_probability_increase",
            }
        )
    suggestions.sort(key=lambda item: -item["confidence_gain"])
    return suggestions[:8]


def target_vocabulary(model, target: int, current: int, limit: int = 24) -> list[str]:
    """Read target-vs-current evidence from a fitted linear text pipeline."""
    steps = getattr(model, "steps", [])
    vectorizer = next((step for _, step in steps if hasattr(step, "get_feature_names_out")), None)
    if vectorizer is None or not steps:
        return []
    classifier = steps[-1][1]
    estimators = [classifier] + [
        getattr(item, "estimator", None)
        for item in getattr(classifier, "calibrated_classifiers_", [])
    ]
    rows = []
    for estimator in estimators:
        raw = getattr(estimator, "coef_", None)
        if raw is None:
            continue
        coefficients = np.asarray(raw.toarray() if hasattr(raw, "toarray") else raw)
        if coefficients.shape[0] == 1 and len(classifier.classes_) == 2:
            weights = coefficients[0] * (1 if target == 1 else -1)
        elif max(target, current) < coefficients.shape[0]:
            weights = coefficients[target] - coefficients[current]
        else:
            continue
        rows.append(weights)
    if not rows:
        return []
    weights = np.mean(rows, axis=0)
    names = vectorizer.get_feature_names_out()
    return [
        str(names[index])
        for index in np.argsort(weights)[::-1]
        if weights[index] > 0 and str(names[index]).isalpha() and len(str(names[index])) > 2
    ][:limit]


class TextCounterfactualExplainer:
    def __init__(
        self,
        config: PolyjuiceConfig | None = None,
        ner_model: str = "en_core_web_sm",
    ):
        self.config = config or PolyjuiceConfig()
        self.ner_model = ner_model

    def explain(
        self,
        model: Any,
        text: str,
        target_label: str,
        class_labels: list[str] | None,
    ) -> dict:
        base = {
            "modality": "text",
            "method": "lime_polyjuice_ner",
            "counterfactuals": [],
            "new_sentences": [],
            "candidate_attempts": [],
            "original_class_terms": [],
            "suggested_replacements": [],
        }
        try:
            if not isinstance(text, str) or not text.strip():
                raise TextCounterfactualError("Please provide text in instance['text'].")
            labels = [str(label) for label in class_labels or []]
            if len(labels) < 2 or str(target_label) not in labels:
                raise TextCounterfactualError(
                    f"Target label '{target_label}' not found in model classes: {labels}"
                )

            target_index = labels.index(str(target_label))
            text_explainer = TextExplainer()
            predict = text_explainer._build_predict_fn(model)
            if predict is None:
                raise TextCounterfactualError(
                    "The uploaded text classifier must expose class probabilities."
                )
            original_scores = np.asarray(predict([text]), dtype=float)[0]
            actual_index = int(original_scores.argmax())
            base.update(
                original_text=text,
                original_prediction=labels[actual_index],
                target_label=labels[target_index],
            )
            if actual_index == target_index:
                return {
                    **base,
                    "counterfactual_status": "already_target",
                    "note": "The text already matches the requested target label.",
                }

            recognizer = get_entity_recognizer(self.ner_model)
            original_entities = recognizer.recognize(text)
            original_lime = text_explainer.explain(
                model, text, target_class=actual_index, method="lime"
            )
            if "error" in original_lime:
                raise TextCounterfactualError(str(original_lime["error"]))
            # Explain the actual original class, not negative weights for a different
            # target class: these differ in multiclass models.
            base["original_class_terms"] = sorted(
                [
                    {"token": str(token), "weight": float(weight)}
                    for token, weight in zip(
                        original_lime.get("tokens", []),
                        original_lime.get("weights", []),
                        strict=False,
                    )
                    if weight > 0
                ],
                key=lambda item: -item["weight"],
            )[:8]
            lime = text_explainer.explain(model, text, target_class=target_index, method="lime")
            if "error" in lime:
                raise TextCounterfactualError(str(lime["error"]))
            weights = [
                {"token": str(token), "weight": float(weight)}
                for token, weight in zip(
                    lime.get("tokens", []), lime.get("weights", []), strict=False
                )
            ]
            prompts, editable = _lime_guided_prompts(text, weights, original_entities)
            unrestricted_prompt = _unprotected_prompt(text, original_entities)
            if not prompts:
                if "[BLANK]" not in unrestricted_prompt:
                    raise TextCounterfactualError("All source words contain protected entities.")
                prompts = [unrestricted_prompt]

            # Expand gradually, then refine the closest classifier-scored seed.
            # Local masks guide the first retries; they do not cap accepted edits.
            edit_limit = self.config.max_editable_words
            expansion_weights = weights
            if hasattr(recognizer, "lexical_info"):
                lexical = recognizer.lexical_info(text)
                content_words = {
                    re.sub(r"^\W+|\W+$", "", text.split()[position]).casefold()
                    for position, info in lexical.items()
                    if info["pos"] in {"NOUN", "VERB", "ADJ", "ADV"}
                }
                expansion_weights = [
                    {**item, "weight": min(item["weight"], -0.000001)}
                    for item in weights
                    if item["token"].casefold() in content_words
                ]
            expanded_prompts, expanded_editable = _lime_guided_prompts(
                text, expansion_weights, original_entities, limit=max(3, edit_limit)
            )
            # A cumulative mask already used in round one can still provide a
            # new search when adjacent blanks become one coherent phrase fill.
            # Compare templates *after* merging, or short phrases get excluded
            # precisely when all their words were already selected by LIME.
            retry_prompts = list(
                dict.fromkeys(
                    re.sub(r"\[BLANK\](?:\s+\[BLANK\])+", "[BLANK]", prompt)
                    for prompt in expanded_prompts
                    if 1 < prompt.count("[BLANK]") <= edit_limit
                )
            )
            retry_prompts = [prompt for prompt in retry_prompts if prompt not in prompts]
            if "[BLANK]" in unrestricted_prompt and unrestricted_prompt not in retry_prompts:
                retry_prompts.append(unrestricted_prompt)
            if len(retry_prompts) > 2:
                retry_prompts = retry_prompts[-2:]
            # Adjacent words form a phrase: one fill can replace the phrase
            # coherently rather than requiring independent, unrelated fills.
            generator = get_generator(self.config)
            unique: list[str] = []
            seen: set[str] = set()
            entity_rejections = 0
            protected_candidates: list[tuple[str, list[Entity]]] = []
            search_rounds = 0
            feedback_seeds: list[str] = []
            refinement_seed_count = 0
            generation_calls = 0
            for stage in range(3):
                generation_source = text
                round_prompts = prompts if stage == 0 else retry_prompts
                requests = [(generation_source, round_prompts)]
                if stage == 2:
                    if not feedback_seeds:
                        continue
                    requests = []
                    for seed in feedback_seeds:
                        # Only source names are protected. Newly introduced
                        # entities must not freeze the next round's edit spans.
                        seed_entities = []
                        source_names = {
                            entity.text.casefold(): entity for entity in original_entities
                        }
                        seed_entities.extend(
                            Entity(match.group(), entity.label, match.start(), match.end())
                            for entity in source_names.values()
                            for match in re.finditer(
                                re.escape(entity.text), seed, flags=re.IGNORECASE
                            )
                        )
                        seed_lime = text_explainer.explain(
                            model, seed, target_class=target_index, method="lime"
                        )
                        if "error" in seed_lime:
                            continue
                        seed_weights = [
                            {"token": str(token), "weight": float(weight)}
                            for token, weight in zip(
                                seed_lime.get("tokens", []),
                                seed_lime.get("weights", []),
                                strict=False,
                            )
                        ]
                        seed_prompts, _ = _lime_guided_prompts(
                            seed, seed_weights, seed_entities, limit=2
                        )
                        broad_prompt = _unprotected_prompt(seed, seed_entities)
                        seed_prompts = list(
                            dict.fromkeys(
                                ([seed_prompts[0]] if seed_prompts else [])
                                + ([broad_prompt] if "[BLANK]" in broad_prompt else [])
                            )
                        )
                        if seed_prompts:
                            requests.append((seed, seed_prompts))
                    refinement_seed_count = len(requests)
                requests = [(source, masks) for source, masks in requests if masks]
                if not requests:
                    continue
                search_rounds += 1
                if stage == 1:
                    editable = expanded_editable
                round_candidates = []
                for generation_source, round_prompts in requests:
                    generation_calls += 1
                    round_candidates.extend(
                        generator.generate(
                            generation_source,
                            round_prompts,
                            control_codes=self.config.control_codes,
                        )
                    )
                for candidate in round_candidates:
                    if not isinstance(candidate, str):
                        continue
                    candidate = candidate.strip()
                    if not candidate or candidate == text.strip() or candidate in seen:
                        continue
                    seen.add(candidate)
                    unique.append(candidate)
                    if any(
                        marker in candidate
                        for marker in ("[BLANK]", "[ANSWER]", "[SEP]", "<|perturb|>")
                    ):
                        continue
                    preserved, candidate_entities = _preserves_counterfactual_entities(
                        text, original_entities, candidate, recognizer
                    )
                    if not preserved:
                        entity_rejections += 1
                        continue
                    protected_candidates.append((candidate, candidate_entities))
                if protected_candidates:
                    round_scores = np.asarray(
                        predict([candidate for candidate, _ in protected_candidates]), dtype=float
                    )
                    if np.any(round_scores.argmax(axis=1) == target_index):
                        break
                    # Prefer progress toward the decision boundary, with fewer
                    # original-text edits breaking ties. Do not refine regressions.
                    original_margin = float(
                        original_scores[target_index]
                        - np.max(np.delete(original_scores, target_index))
                    )
                    ranked = sorted(
                        zip(protected_candidates, round_scores, strict=True),
                        key=lambda entry: (
                            -float(
                                entry[1][target_index] - np.max(np.delete(entry[1], target_index))
                            ),
                            _changes(text, entry[0][0])[1],
                        ),
                    )
                    if not ranked:
                        continue
                    feedback_seeds = [
                        candidate
                        for (candidate, _), row in ranked
                        if float(row[target_index] - np.max(np.delete(row, target_index)))
                        > original_margin
                    ][:3]

            verified: list[dict] = []
            if protected_candidates:
                scores = np.asarray(
                    predict([candidate for candidate, _ in protected_candidates]), dtype=float
                )
                for (candidate, _), row in zip(protected_candidates, scores, strict=False):
                    predicted_index = int(row.argmax())
                    if predicted_index != target_index:
                        continue
                    changes, changed_count = _changes(text, candidate)
                    verified.append(
                        {
                            "text": candidate,
                            "predicted_label": labels[predicted_index],
                            "target_probability": round(float(row[target_index]), 4),
                            "confidence_gain": round(
                                float(row[target_index] - original_scores[target_index]), 4
                            ),
                            "changed_token_count": changed_count,
                            "replacements": changes,
                            "preserved_entities": [entity.public() for entity in original_entities],
                            "entity_preservation_verified": True,
                            "target_class_verified": True,
                            "generation_source": "polyjuice",
                        }
                    )
            verified.sort(key=lambda item: -item["target_probability"])
            selected = verified[: self.config.return_limit]
            # Expose unsuccessful generations for inspection without promoting
            # them into the verified counterfactual contract.
            attempts = []
            if unique and not selected:
                attempt_scores = np.asarray(predict(unique), dtype=float)
                for candidate, row in zip(unique, attempt_scores, strict=True):
                    reasons = []
                    malformed = any(
                        marker in candidate
                        for marker in ("[BLANK]", "[ANSWER]", "[SEP]", "<|perturb|>")
                    )
                    entity_ok, _ = _preserves_counterfactual_entities(
                        text, original_entities, candidate, recognizer
                    )
                    target_ok = int(row.argmax()) == target_index
                    if malformed:
                        reasons.append("unresolved_generation_markers")
                    if not entity_ok:
                        reasons.append("protected_entities_changed")
                    if not target_ok:
                        reasons.append("target_label_not_reached")
                    attempts.append(
                        {
                            "text": candidate,
                            "predicted_label": labels[int(row.argmax())],
                            "target_probability": round(float(row[target_index]), 4),
                            "changed_token_count": _changes(text, candidate)[1],
                            "entity_preservation_verified": bool(entity_ok),
                            "target_class_verified": bool(target_ok),
                            "status": "rejected" if reasons else "verified",
                            "rejection_reasons": reasons,
                        }
                    )
                attempts.sort(
                    key=lambda item: (
                        item["status"] != "verified",
                        -item["target_probability"],
                        item["changed_token_count"],
                    )
                )
            supporting = sorted(
                (item for item in weights if item["weight"] > 0),
                key=lambda item: item["weight"],
                reverse=True,
            )
            opposing = sorted(
                (item for item in weights if item["weight"] < 0),
                key=lambda item: item["weight"],
            )
            return {
                **base,
                "counterfactual_status": ("candidates_found" if selected else "no_candidate_found"),
                "counterfactuals": selected,
                "new_sentences": [item["text"] for item in selected],
                "candidate_attempts": attempts[:5],
                "suggested_replacements": _replacement_guidance(
                    text,
                    protected_candidates,
                    original_entities,
                    recognizer,
                    predict,
                    labels,
                    target_index,
                    original_scores,
                ),
                "protected_entities": [entity.public() for entity in original_entities],
                "editable_positions": editable,
                "supporting_tokens": supporting[:5],
                "opposing_tokens": opposing[:5],
                "highlighted_text": lime.get("highlighted_text"),
                "candidate_generation_summary": {
                    "search_rounds": search_rounds,
                    "generation_calls": generation_calls,
                    "refinement_seeds": refinement_seed_count,
                    "generated": len(unique),
                    "rejected_for_entity_change": entity_rejections,
                    "classifier_verified": len(verified),
                    "returned": len(selected),
                    "attempts_returned": min(5, len(attempts)),
                },
                "note": None
                if selected
                else ("No entity-preserving Polyjuice candidate reached the target class."),
            }
        except Exception as exc:
            return {
                **base,
                "counterfactual_status": "error",
                "error": f"Text counterfactual generation failed: {exc}",
            }


__all__ = [
    "Entity",
    "PolyjuiceConfig",
    "TextCounterfactualExplainer",
    "changes_protected_entity_token",
    "decode_polyjuice_blanks",
    "preserves_entities",
]
