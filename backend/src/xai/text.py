"""Text explainer: LIME for text and attention-weight extraction."""

from contextlib import suppress
from typing import Any

import numpy as np

from src.xai.base import ExplainerBase


class TextExplainer(ExplainerBase):
    """Generates token-level attributions for text classifiers.

    Supports LIME for arbitrary black-box text classifiers and
    attention-weight extraction for transformer-based models.
    """

    def explain(
        self,
        model: Any,
        instance: str | list[str],
        target_class: int | None = None,
        method: str = "auto",
        tokenizer: Any | None = None,
        n_samples: int = 500,
        **kwargs,
    ) -> dict:
        """Return local explanation for a single text instance.

        Args:
            model: A text classifier. Can be a Hugging Face pipeline,
                   an sklearn pipeline with a vectorizer, or a callable.
            instance: A single text string, or a list with one string.
            target_class: Index of the class to explain. If None,
                          uses the predicted class.
            method: "auto", "lime", or "attention".
            tokenizer: Optional tokenizer (Hugging Face) for attention
                       extraction.
            n_samples: Number of LIME perturbations.

        Returns:
            Dict with keys: method, predicted_label, tokens, weights,
            highlighted_text, error (str|None).
        """
        if isinstance(instance, list):
            if len(instance) == 0:
                return {"error": "Empty text input.", "method": method}
            instance = instance[0]

        if not isinstance(instance, str) or not instance.strip():
            return {"error": "Text input must be a non-empty string.", "method": method}

        try:
            if method == "lime":
                return self._lime_explain(model, instance, target_class, n_samples)

            if method in ("attention", "auto") and self._is_transformer_model(model):
                result = self._attention_explain(model, instance, target_class, tokenizer)
                if "error" not in result:
                    return result
                if method == "attention":
                    return result

            return self._lime_explain(model, instance, target_class, n_samples)

        except Exception as exc:
            return {"error": f"Text explanation failed: {exc}", "method": method}

    def global_explain(
        self,
        model: Any,
        training_data: Any,
        method: str = "lime",
        n_samples: int = 100,
        tokenizer: Any | None = None,
        **kwargs,
    ) -> dict:
        """Return global token importance aggregated across the corpus.

        Args:
            model: A text classifier.
            training_data: Iterable of text strings, or a list of strings.
            method: "lime" or "attention".
            n_samples: Number of LIME perturbations per document.

        Returns:
            Dict with method, top_tokens, sample_count, and weight_interpretation.
            Each top-token entry includes its mean absolute attribution weight.
        """
        err = self._check_training_data(training_data)
        if err is not None:
            return err

        try:
            samples = self._normalize_corpus(training_data)
            if not samples:
                return {"error": "Training data contained no valid text samples."}

            samples = samples[:n_samples]
            token_weights: dict[str, dict[str, list[float]]] = {}
            count = 0

            for text in samples:
                if not isinstance(text, str) or not text.strip():
                    continue
                if method == "attention" and self._is_transformer_model(model):
                    result = self._attention_explain(
                        model, text, target_class=None, tokenizer=tokenizer
                    )
                else:
                    result = self._lime_explain(
                        model, text, target_class=None, n_samples=min(n_samples, 50)
                    )

                if "error" in result:
                    continue

                target_class = str(result.get("predicted_label", "unknown"))
                for token, weight in zip(
                    result.get("tokens", []), result.get("weights", []), strict=False
                ):
                    token_weights.setdefault(token, {}).setdefault(target_class, []).append(
                        float(weight)
                    )
                count += 1

            if count == 0:
                return {"error": "No valid explanations generated for global summary."}

            aggregated = []
            for token, weights_by_class in token_weights.items():
                target_class = max(
                    weights_by_class,
                    key=lambda label: float(np.mean(weights_by_class[label])),
                )
                all_weights = [
                    weight for weights in weights_by_class.values() for weight in weights
                ]
                aggregated.append(
                    {
                        "token": token,
                        "target_class": target_class,
                        "mean_abs_weight": round(float(np.mean(np.abs(all_weights))), 4),
                    }
                )
            aggregated.sort(key=lambda x: x["mean_abs_weight"], reverse=True)

            return {
                "method": f"{method}_global",
                "top_tokens": aggregated[:50],
                "sample_count": count,
                "weight_interpretation": (
                    "mean absolute attribution weight; larger values indicate "
                    "stronger average influence on class decisions"
                ),
            }

        except Exception as exc:
            return {"error": f"Global text explanation failed: {exc}"}

    def _lime_explain(
        self,
        model: Any,
        text: str,
        target_class: int | None,
        n_samples: int,
    ) -> dict:
        """Run LIME for text classification."""
        try:
            from lime.lime_text import LimeTextExplainer
        except ImportError as exc:
            return {
                "error": f"lime is required for text explanation: {exc}",
                "method": "lime",
            }

        try:
            class_names = self._resolve_class_names(model)
            explainer = LimeTextExplainer(class_names=class_names)

            predict_fn = self._build_predict_fn(model)
            if predict_fn is None:
                return {
                    "error": (
                        "Model is not callable for LIME — provide a sklearn pipeline "
                        "or HF pipeline."
                    ),
                    "method": "lime",
                }

            class_selection = (
                {"top_labels": 1} if target_class is None else {"labels": (target_class,)}
            )
            explanation = explainer.explain_instance(
                text,
                predict_fn,
                num_features=min(20, max(1, len(text.split()))),
                num_samples=n_samples,
                **class_selection,
            )

            if target_class is not None and target_class not in explanation.local_exp:
                target_class = None
            if target_class is None:
                if explanation.top_labels is not None:
                    try:
                        target_class = int(explanation.top_labels[0])
                    except (IndexError, TypeError):
                        target_class = None
                if target_class is None or target_class not in explanation.local_exp:
                    if explanation.local_exp:
                        target_class = int(list(explanation.local_exp.keys())[0])
                    else:
                        return {"error": "LIME could not identify a top label."}

            raw_weights = explanation.as_list(label=target_class)

            tokens, weights = self._parse_lime_weights(raw_weights)

            predicted_label = self._format_label(model, target_class)
            highlighted = self._build_highlighted_text(text, tokens, weights)

            return {
                "method": "lime",
                "predicted_label": predicted_label,
                "predicted_class_index": int(target_class),
                "tokens": tokens,
                "weights": [round(float(w), 4) for w in weights],
                "highlighted_text": highlighted,
            }

        except Exception as exc:
            return {"error": f"LIME text failed: {exc}", "method": "lime"}

    def _attention_explain(
        self,
        model: Any,
        text: str,
        target_class: int | None,
        tokenizer: Any | None,
    ) -> dict:
        """Extract attention weights from a transformer model."""
        try:
            import torch
        except ImportError as exc:
            return {
                "error": f"PyTorch is required for attention extraction: {exc}",
                "method": "attention",
            }

        try:
            tok = tokenizer or self._resolve_tokenizer(model)
            if tok is None:
                return {
                    "error": "No tokenizer available — pass `tokenizer` explicitly.",
                    "method": "attention",
                }

            internal_model, input_keys = self._resolve_transformer_model(model)

            encoded = tok(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )

            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")

            outputs = self._forward_with_attentions(
                internal_model,
                encoded,
                input_keys,
                torch,
            )

            if not outputs.attentions:
                return {
                    "error": "Model did not return attention weights.",
                    "method": "attention",
                }

            last_layer = outputs.attentions[-1]
            cls_attn = last_layer[:, :, 0, :].mean(dim=1)
            if attention_mask is not None:
                cls_attn = cls_attn * attention_mask.float()
                cls_attn = cls_attn / cls_attn.sum(dim=-1, keepdim=True).clamp(min=1e-9)

            weights = cls_attn[0].cpu().numpy()
            tokens = tok.convert_ids_to_tokens(input_ids[0].tolist())

            if target_class is None:
                try:
                    with torch.no_grad():
                        logits = internal_model(
                            **{k: v for k, v in encoded.items() if k in input_keys}
                        ).logits
                    target_class = int(torch.argmax(logits, dim=-1).item())
                except Exception:  # noqa: S110 — restore is best-effort after attention inference.
                    target_class = 0

            predicted_label = self._format_label(model, target_class)
            highlighted = self._build_highlighted_tokens(tokens, weights)

            return {
                "method": "attention",
                "predicted_label": predicted_label,
                "predicted_class_index": int(target_class),
                "tokens": tokens,
                "weights": [round(float(w), 4) for w in weights],
                "highlighted_text": highlighted,
            }

        except Exception as exc:
            return {"error": f"Attention extraction failed: {exc}", "method": "attention"}

    def _forward_with_attentions(
        self, model: Any, encoded: dict, input_keys: list[str], torch
    ) -> Any:
        """Run a transformer forward pass, retrying with eager attention if needed."""
        model_inputs = {k: v for k, v in encoded.items() if k in input_keys}

        with torch.no_grad():
            outputs = model(
                **model_inputs,
                output_attentions=True,
                return_dict=True,
            )

        if outputs.attentions:
            return outputs

        if not hasattr(model, "set_attn_implementation"):
            return outputs

        original_impl = self._get_attention_implementation(model)
        if original_impl == "eager":
            return outputs

        try:
            model.set_attn_implementation("eager")
            with torch.no_grad():
                eager_outputs = model(
                    **model_inputs,
                    output_attentions=True,
                    return_dict=True,
                )
        finally:
            if original_impl and original_impl != "eager":
                with suppress(Exception):
                    model.set_attn_implementation(original_impl)

        return eager_outputs

    def _get_attention_implementation(self, model: Any) -> str | None:
        """Best-effort lookup of the transformer's active attention backend."""
        config = getattr(model, "config", None)
        if config is None:
            return None
        return getattr(config, "_attn_implementation", None) or getattr(
            config, "attn_implementation", None
        )

    def _build_predict_fn(self, model: Any):
        """Wrap a model into a list[str] -> 2D probability array for LIME."""
        try:
            from transformers import Pipeline

            if isinstance(model, Pipeline):

                def predict_fn(texts: list[str]) -> np.ndarray:
                    outputs = model(texts, top_k=None)
                    return self._align_hf_outputs(outputs, model.model.config.num_labels)

                return predict_fn
        except ImportError:
            pass

        if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
            classes = list(model.classes_)

            def predict_fn(texts: list[str]) -> np.ndarray:
                return np.asarray(model.predict_proba(texts))

            predict_fn._class_names = [str(c) for c in classes]
            return predict_fn

        if hasattr(model, "predict_proba"):

            def predict_fn(texts: list[str]) -> np.ndarray:
                return np.asarray(model.predict_proba(texts))

            return predict_fn

        if callable(model):

            def predict_fn(texts: list[str]) -> np.ndarray:
                raw = model(texts)
                return np.asarray(self._coerce_to_2d(raw))

            return predict_fn

        return None

    def _align_hf_outputs(self, outputs: list[list[dict]], n_classes: int) -> np.ndarray:
        """Convert Hugging Face `top_k=None` outputs to a 2D probability matrix."""
        matrix = np.zeros((len(outputs), n_classes), dtype=np.float32)
        for i, row in enumerate(outputs):
            for entry in row:
                idx = int(entry.get("index", entry.get("label", 0)))
                if 0 <= idx < n_classes:
                    matrix[i, idx] = float(entry.get("score", 0.0))
        return matrix

    def _coerce_to_2d(self, raw: Any) -> list[list[float]]:
        """Coerce various model outputs to a 2D [[...], [...]] list."""
        if isinstance(raw, np.ndarray):
            if raw.ndim == 1:
                return [[float(x)] for x in raw]
            return raw.tolist()

        if isinstance(raw, list):
            if not raw:
                return [[0.0]]
            if isinstance(raw[0], (list, np.ndarray)):
                return [list(map(float, row)) for row in raw]
            return [[float(x)] for x in raw]

        return [[0.0]]

    def _is_transformer_model(self, model: Any) -> bool:
        """Heuristic check for a Hugging Face transformer-style model."""
        try:
            from transformers import Pipeline, PreTrainedModel

            return isinstance(model, (Pipeline, PreTrainedModel))
        except ImportError:
            return False

    def _resolve_transformer_model(self, model: Any) -> tuple[Any, list[str]]:
        """Unwrap a HF Pipeline to its internal model + accepted input keys."""
        try:
            from transformers import Pipeline, PreTrainedModel

            if isinstance(model, Pipeline):
                internal = model.model
                if isinstance(internal, PreTrainedModel):
                    return internal, ["input_ids", "attention_mask", "token_type_ids"]

            if hasattr(model, "config") and hasattr(model, "forward"):
                return model, ["input_ids", "attention_mask", "token_type_ids"]
        except ImportError:
            pass

        return model, ["input_ids", "attention_mask", "token_type_ids"]

    def _resolve_tokenizer(self, model: Any) -> Any | None:
        """Try to find a tokenizer attached to a HF Pipeline / model."""
        try:
            from transformers import Pipeline, PreTrainedTokenizer

            if isinstance(model, Pipeline) and isinstance(model.tokenizer, PreTrainedTokenizer):
                return model.tokenizer
            if hasattr(model, "tokenizer") and isinstance(model.tokenizer, PreTrainedTokenizer):
                return model.tokenizer
        except ImportError:
            return None
        return None

    def _resolve_class_names(self, model: Any) -> list[str] | None:
        """Resolve human-readable class names from a model."""
        classes = getattr(model, "classes_", None)
        if classes is not None:
            return [str(c) for c in classes]
        try:
            from transformers import Pipeline

            if isinstance(model, Pipeline):
                cfg = model.model.config
                id2label = getattr(cfg, "id2label", None)
                if id2label:
                    return [str(id2label[i]) for i in sorted(id2label.keys())]
        except (ImportError, AttributeError):
            pass
        return None

    def _format_label(self, model: Any, class_index: int) -> str:
        """Resolve a class index into a human-readable label."""
        names = self._resolve_class_names(model)
        if names and 0 <= int(class_index) < len(names):
            return names[int(class_index)]
        return f"class_{int(class_index)}"

    def _parse_lime_weights(self, raw_weights: list[tuple]) -> tuple[list[str], list[float]]:
        """Convert LIME `(token, weight)` tuples into aligned lists."""
        tokens: list[str] = []
        weights: list[float] = []
        for entry in raw_weights:
            if isinstance(entry, tuple) and len(entry) == 2:
                tokens.append(str(entry[0]))
                weights.append(float(entry[1]))
        return tokens, weights

    def _build_highlighted_text(self, text: str, tokens: list[str], weights: list[float]) -> str:
        """Build a sentence with token weights appended for LIME output."""
        if not tokens:
            return text

        lookup = {}
        for token, weight in zip(tokens, weights, strict=False):
            lookup.setdefault(token, []).append(weight)
        for token in lookup:
            lookup[token] = float(np.mean(lookup[token]))

        words = text.split()
        annotated = []
        for word in words:
            if word in lookup:
                annotated.append(f"{word}[{lookup[word]:.3f}]")
            else:
                annotated.append(word)
        return " ".join(annotated)

    def _build_highlighted_tokens(self, tokens: list[str], weights: np.ndarray) -> str:
        """Build a human-readable token+weight string for attention output."""
        if len(tokens) != len(weights):
            return " ".join(tokens)
        return " ".join(f"{tok}[{w:.3f}]" for tok, w in zip(tokens, weights, strict=False))

    def _normalize_corpus(self, training_data: Any) -> list[str]:
        """Coerce training data into a list of strings."""
        if isinstance(training_data, str):
            return [training_data]
        if isinstance(training_data, list):
            return [t for t in training_data if isinstance(t, str)]
        try:
            if hasattr(training_data, "tolist"):
                return [str(t) for t in training_data.tolist()]
        except Exception:  # noqa: S110 — data conversion is optional; use the fallback iterator.
            pass
        try:
            return [str(t) for t in training_data]
        except TypeError:
            return []
