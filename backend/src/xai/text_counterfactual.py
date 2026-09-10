"""LIME-guided Polyjuice counterfactuals with exact entity preservation."""

from __future__ import annotations

import re
import threading
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Callable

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

    def generate(self, original: str, blanked_sentences: list[str]) -> list[str]:
        generated: list[str] = []
        prompts = blanked_sentences or [original]
        for blanked in prompts:
            for control in self.CONTROL_CODES:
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
                    if candidate:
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
    fills = completion.split("[ANSWER]")[:blank_count]
    if len(fills) < blank_count:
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
            prompt = text[:start] + "[BLANK]" + text[end:]
            prompts.append(prompt)
            editable.append(
                {"position": index, "word": word, "weight": float(item["weight"])}
            )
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
            masked = masked[:start] + "[BLANK]" + masked[end:]
        prompts.append(masked)
    return list(dict.fromkeys(prompts)), editable


def _entity_signature(entities: list[Entity]) -> Counter:
    return Counter((entity.text.casefold(), entity.label) for entity in entities)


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
            1
            for item in original_entities
            if item.text.casefold() == entity.text.casefold()
        ):
            return False, candidate_entities
    return True, candidate_entities


def changes_protected_entity_token(
    original: str, candidate: str, entities: list[Entity]
) -> bool:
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
    for operation, i1, i2, _, _ in SequenceMatcher(
        None, left, right, autojunk=False
    ).get_opcodes():
        if operation != "equal" and protected_positions.intersection(range(i1, i2)):
            return True
    return False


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
            lime = text_explainer.explain(
                model, text, target_class=target_index, method="lime"
            )
            if "error" in lime:
                raise TextCounterfactualError(str(lime["error"]))
            weights = [
                {"token": str(token), "weight": float(weight)}
                for token, weight in zip(lime.get("tokens", []), lime.get("weights", []))
            ]
            prompts, editable = _lime_guided_prompts(text, weights, original_entities)
            if not prompts:
                raise TextCounterfactualError(
                    "LIME found no target-opposing word outside the protected entities."
                )

            raw_candidates = get_generator(self.config).generate(text, prompts)
            unique = list(
                dict.fromkeys(
                    candidate.strip()
                    for candidate in raw_candidates
                    if isinstance(candidate, str) and candidate.strip() != text.strip()
                )
            )
            entity_rejections = 0
            protected_candidates: list[tuple[str, list[Entity]]] = []
            for candidate in unique:
                preserved, candidate_entities = preserves_entities(
                    original_entities, candidate, recognizer
                )
                if not preserved or changes_protected_entity_token(
                    text, candidate, original_entities
                ):
                    entity_rejections += 1
                    continue
                protected_candidates.append((candidate, candidate_entities))

            verified: list[dict] = []
            if protected_candidates:
                scores = np.asarray(
                    predict([candidate for candidate, _ in protected_candidates]), dtype=float
                )
                for (candidate, candidate_entities), row in zip(protected_candidates, scores):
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
                            "preserved_entities": [
                                entity.public() for entity in candidate_entities
                            ],
                            "entity_preservation_verified": True,
                            "target_class_verified": True,
                        }
                    )
            verified.sort(
                key=lambda item: (item["changed_token_count"], -item["target_probability"])
            )
            selected = verified[: self.config.return_limit]
            supporting = sorted(
                (item for item in weights if item["weight"] > 0),
                key=lambda item: item["weight"], reverse=True,
            )
            opposing = sorted(
                (item for item in weights if item["weight"] < 0),
                key=lambda item: item["weight"],
            )
            return {
                **base,
                "counterfactual_status": (
                    "candidates_found" if selected else "no_candidate_found"
                ),
                "counterfactuals": selected,
                "new_sentences": [item["text"] for item in selected],
                "protected_entities": [entity.public() for entity in original_entities],
                "editable_positions": editable,
                "supporting_tokens": supporting[:5],
                "opposing_tokens": opposing[:5],
                "highlighted_text": lime.get("highlighted_text"),
                "candidate_generation_summary": {
                    "generated": len(unique),
                    "rejected_for_entity_change": entity_rejections,
                    "classifier_verified": len(verified),
                    "returned": len(selected),
                },
                "note": None if selected else (
                    "No entity-preserving Polyjuice candidate reached the target class."
                ),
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
