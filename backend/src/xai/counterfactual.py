"""Counterfactual explainer: DiCE wrapper with synthetic fallback."""

from typing import Any

from src.xai.base import ExplainerBase
from src.xai.tabular import TabularExplainer
from src.models import loader
from src.xai.anchor_tabular import AnchorTabularExplainer


def _prediction_label(model: Any, prediction: Any) -> str:
    """Return a display label for either encoded or native class predictions."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        return str(prediction)
    if prediction in classes:
        return str(prediction)
    try:
        index = int(prediction)
    except (TypeError, ValueError):
        return str(prediction)
    return str(classes[index]) if 0 <= index < len(classes) else str(prediction)


def _class_value(model: Any, target_class: str) -> Any:
    """Resolve a requested display label to the model's native class value."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        return int(target_class)
    for value in classes:
        if str(value) == str(target_class):
            return value
    raise ValueError(f"Target class '{target_class}' not found")


class CounterfactualExplainer(ExplainerBase):
    """DiCE counterfactual with automatic synthetic dataset fallback."""

    def explain(
        self,
        model: Any,
        instance: dict | list[dict],
        target_class: str | None = None,
        training_data: Any = None,
        feature_names: list[str] | None = None,
        total_steps: int = 5,
        n_cf: int = 3,
        **kwargs,
    ) -> dict:
        """Generate counterfactual explanations.

        Args:
            model: Sklearn classifier.
            instance: Dict of feature values.
            target_class: Target class label (for "how to be that").
                          If None, target is opposite of current prediction.
            training_data: Required for DiCE's DatasetWrapper.
            feature_names: Ordered feature names.
            total_steps: DiCE optimization steps.
            n_cf: Number of counterfactuals to generate.

        Returns:
            Dict with keys: counterfactuals, method, original_prediction,
            target_label, data_source, warning (str|None), error (str|None).
        """

        # This tool supports classification models only.
        if not hasattr(model, "classes_") or model.classes_ is None:
            return {
                "error": (
                    "explain_how_to_be_that supports classification "
                    "models only. Regression models are not supported."
                ),
                "method": "unsupported",
                "counterfactuals": [],
                "n_found": 0,
            }

        if isinstance(instance, list):
            instance = instance[0] if len(instance) == 1 else instance

        try:
            import numpy as np
            import pandas as pd

            instance_df = pd.DataFrame(
                [instance] if isinstance(instance, dict) else instance,
                columns=feature_names,
            )

            current_pred = model.predict(instance_df)[0]
            current_label = loader.prediction_label(model, current_pred)
            current_label = _prediction_label(model, current_pred)

            current_pred = model.predict(instance_df)[0]
            current_label = loader.prediction_label(model, current_pred)

            # Resolve target class
            if target_class is None:
                # Pick any class != current
                if hasattr(model, "classes_") and model.classes_ is not None:
                    other_classes = [
                        c for c in model.classes_ if str(c) != current_label]
                    target_class = str(
                        other_classes[0]) if other_classes else current_label
                else:
                    target_class = current_label

            # Validate the requested target class.
            classes = getattr(model, "classes_", None)

            if classes is not None:
                available_classes = [str(c) for c in classes]

                if str(target_class) not in available_classes:
                    return {
                        "original_prediction": current_label,
                        "target_label": str(target_class),
                        "counterfactuals": [],
                        "n_found": 0,
                        "method": "validation",
                        "data_source": None,
                        "error": (
                            f"Invalid target class '{target_class}'. "
                            f"Available classes: {available_classes}"
                        ),
                    }

            # The requested prediction is already achieved.
            if current_label == str(target_class):
                return {
                    "original_prediction": current_label,
                    "target_label": str(target_class),
                    "counterfactuals": [],
                    "n_found": 0,
                    "method": "already_satisfied",
                    "data_source": None,
                    "warning": (
                        "The model already predicts the requested "
                        "target class. No feature changes are necessary."
                    ),
                }

            # Try DiCE with real data first
            if training_data is not None:
                result = self._dice_counterfactual(
                    model, instance, target_class, training_data,
                    feature_names, total_steps, n_cf, current_label,
                )
                if result is not None:
                    return result

            # Synthetic fallback — always available
            return self._synthetic_counterfactual(
                model,
                instance,
                target_class,
                feature_names,
                current_label,
                n_cf,
                training_data=training_data,
            )

        except Exception as exc:
            return {"error": f"Counterfactual explanation failed: {exc}"}

    # ------------------------------------------------------------------
    # DiCE path
    # ------------------------------------------------------------------

    def _dice_counterfactual(
        self,
        model: Any,
        instance: dict,
        target_class: str,
        training_data: Any,
        feature_names: list[str] | None,
        total_steps: int,
        n_cf: int,
        current_label: str,
    ) -> dict | None:
        """Run DiCE with real training data. Returns None on failure."""
        try:
            import numpy as np
            import pandas as pd
            import dice_ml

            # Build DataFrame from training data
            if isinstance(training_data, pd.DataFrame):
                df = training_data.copy()
            else:
                cols = feature_names or [
                    f"feature_{i}" for i in range(training_data.shape[1] - 1)]
                df = pd.DataFrame(training_data, columns=cols + ["target"])

            # Ensure target column exists
            if "target" not in df.columns:
                df["target"] = model.predict(df[feature_names])

            # Determine continuous features
            continuous_features = [
                col for col in df.columns
                if col != "target" and pd.api.types.is_numeric_dtype(df[col])
            ]

            data_dice = dice_ml.Data(
                dataframe=df,
                continuous_features=continuous_features,
                outcome_name="target",
            )

            model_dice = dice_ml.Model(model=model, backend="sklearn")
            exp = dice_ml.Dice(data_dice, model_dice, method="random")

            # Resolve the requested label to the model's class index.
            classes = getattr(model, "classes_", None)

            if classes is None:
                raise ValueError(
                    "DiCE classification requires model.classes_."
                )

            target_index = next(
                (
                    idx
                    for idx, value in enumerate(classes)
                    if str(value) == str(target_class)
                ),
                None,
            )

            if target_index is None:
                raise ValueError(
                    f"Unknown target class '{target_class}'. "
                    f"Available classes: {list(classes)}"
                )

            # Keep the model's expected feature order.
            feature_names = feature_names or list(instance.keys())

            query_instance = pd.DataFrame(
                [instance],
                columns=feature_names,
            )

            cf = exp.generate_counterfactuals(
                query_instance,
                total_CFs=n_cf,
                desired_class=target_index,
            )

            cf_df = cf.cf_examples_list[0].final_cfs_df

            if cf_df is None:
                cf_df = pd.DataFrame()

            counterfactuals = []
            feature_cols = [c for c in cf_df.columns if c not in ("target",)]
            for _, row in cf_df.iterrows():
                changes = {}
                for fname in feature_names:
                    if fname not in row.index:
                        continue

                    orig = instance[fname]
                    new_val = row[fname]

                    if str(orig) != str(new_val):
                        if isinstance(orig, (int, float, np.number)) and \
                                isinstance(new_val, (int, float, np.number)):
                            diff = round(float(new_val) - float(orig), 4)
                        else:
                            diff = None

                        changes[fname] = {
                            "original": orig.item() if isinstance(orig, np.generic) else orig,
                            "counterfactual": (
                                new_val.item()
                                if isinstance(new_val, np.generic)
                                else new_val
                            ),
                            "difference": diff,
                        }
                if changes:
                    candidate_df = pd.DataFrame(
                        [{name: row[name] for name in feature_names}],
                        columns=feature_names,
                    )

                    raw_pred = model.predict(candidate_df)[0]
                    pred = loader.prediction_label(model, raw_pred)

                    if pred == str(target_class):
                        counterfactuals.append({
                            "feature_changes": changes,
                            "predicted_label": pred,
                        })

            return {
                "original_prediction": current_label,
                "target_label": target_class,
                "counterfactuals": counterfactuals[:n_cf],
                "n_found": len(counterfactuals),
                "method": "dice",
                "data_source": "real",
                "warning": None,
            }

        except ImportError as exc:
            print(f"DiCE import failed: {exc}")
            return None

        except Exception as exc:
            import traceback
            print(f"DiCE failed: {exc}")
            traceback.print_exc()
            return None

    # ------------------------------------------------------------------
    # Synthetic fallback
    # ------------------------------------------------------------------

    def _synthetic_counterfactual(
            self,
        model: Any,
        instance: dict | list[dict],
        target_class: str,
        feature_names: list[str] | None,
        current_label: str,
        n_cf: int = 3,
        training_data: Any = None,
    ) -> dict:
        """Generate counterfactuals by changing one or a few real feature values.

        Works for mixed tabular data because it samples candidate values from
        the uploaded training data and always calls model.predict() with a
        DataFrame containing the correct column names.
        """
        import random
        import pandas as pd

        if isinstance(instance, list):
            instance = instanc[0]

        instance_df = pd.DataFrame([instance], columns=feature_names)

        candidate_values = {}

        if training_data is not None:
            if isinstance(training_data, pd.DataFrame):
                train_df = training_data.copy()
            else:
                train_df = pd.DataFrame(
                    training_data,
                    columns=feature_names,
                )

            train_df = train_df.loc[
                :, [f for f in feature_names if f in train_df.columns]
            ]

            for fname in feature_names:
                if fname in train_df.columns:
                    values = [
                        value
                        for value in train_df[fname].dropna().unique().tolist()
                        if str(value) != str(instance.get(fname))
                    ]
                    if values:
                        candidate_values[fname] = values[:20]

        # Fallback when training data is unavailable
        if not candidate_values:
            for fname in feature_names:
                value = instance.get(fname)

                if isinstance(value, (int, float)):
                    candidate_values[fname] = [
                        value * 0.5,
                        value * 1.5,
                        value + 1,
                        max(0, value - 1),
                    ]

        # Find target class index
        if hasattr(model, "classes_") and model.classes_ is not None:
            classes_list = list(model.classes_)
            try:
                target_value = _class_value(model, target_class)
            except (ValueError, IndexError):
                return {
                    "original_prediction": current_label,
                    "target_label": target_class,
                    "counterfactuals": [],
                    "n_found": 0,
                    "method": "synthetic",
                    "data_source": "synthetic",
                    "warning": (
                        f"Target class '{target_class}' not found. "
                        f"Available: {classes_list}"
                    ),
                }
        else:
            target_value = int(target_class)

        results = []
        tested = set()

        # Try single-feature changes first, because they are easiest to explain.
        for fname in feature_names:
            for new_value in candidate_values.get(fname, []):
                candidate = dict(instance)
                candidate[fname] = new_value

                key = tuple((f, str(candidate.get(f))) for f in feature_names)
                if key in tested:
                    continue
                tested.add(key)

                candidate_df = pd.DataFrame([candidate], columns=feature_names)
                pred = model.predict(candidate_df)[0]
                pred_label = loader.prediction_label(model, pred)

                if pred_label == str(target_class):
                    results.append({
                        "feature_changes": {
                            fname: {
                                "original": instance.get(fname),
                                "counterfactual": new_value,
                                "difference": (
                                    round(float(new_value) -
                                          float(instance[fname]), 4)
                                    if isinstance(new_value, (int, float))
                                    and isinstance(instance[fname], (int, float))
                                    else None
                                ),
                            }
                        },
                        "predicted_label": pred_label,
                    })

                if len(results) >= n_cf:
                    return {
                        "original_prediction": current_label,
                        "target_label": target_class,
                        "counterfactuals": results,
                        "n_found": len(results),
                        "method": "synthetic",
                        "data_source": (
                            "training_data_values"
                            if training_data is not None
                            else "synthetic"
                        ),
                        "warning": None,
                    }

        if not results:
            return {
                "original_prediction": current_label,
                "target_label": target_class,
                "counterfactuals": [],
                "n_found": 0,
                "method": "synthetic",
                "data_source": "training_data_values" if training_data is not None else "synthetic",
                "warning": (
                    "Could not find counterfactual within search budget. "
                    "Try a different target class or allow more feature changes."
                ),
            }

        return {
            "original_prediction": current_label,
            "target_label": target_class,
            "counterfactuals": results[:n_cf],
            "n_found": len(results),
            "method": "synthetic",
            "data_source": "training_data_values" if training_data is not None else "synthetic",
            "warning": None,
        }

    # ------------------------------------------------------------------
    # Stability search (for explain_how_to_still_be_this)
    # ------------------------------------------------------------------
    def _anchor_stability_search(
        self,
        model: Any,
        instance: dict,
        feature_names: list[str],
        training_data: Any,
        threshold: float = 0.95,
    ) -> dict:
        """Find Anchor rules with a bounded model-prediction budget."""
        import numpy as np
        import pandas as pd

        if training_data is None:
            return {
                "error": "Training data is required for Anchor stability analysis.",
                "method": "anchor",
            }

        try:
            frame = (
                training_data
                if isinstance(training_data, pd.DataFrame)
                else pd.DataFrame(training_data, columns=feature_names)
            )

            frame = frame.loc[:, feature_names].copy()

            if frame.empty:
                return {"error": "Training data is empty.", "method": "anchor"}

            # Use only 50 training rows for Anchor
            max_training_rows = 200

            if len(frame) > max_training_rows:
                frame = frame.sample(
                    n=max_training_rows,
                    random_state=42,
                ).reset_index(drop=True)

            instance_df = pd.DataFrame([instance], columns=feature_names)

            current_prediction = loader.prediction_label(
                model, model.predict(instance_df)[0]
            )

            prepared = TabularExplainer()._prepare_tabular_explanation_inputs(
                model, instance_df, frame, feature_names
            )

            encoded_instance = prepared["instance"]
            encoded_training = prepared["training_data"]
            categorical_names = prepared["categorical_names"]
            predict_fn = prepared["predict_fn"]

            class_names = [str(value) for value in model.classes_]

            if encoded_training is None:
                return {
                    "error": "Encoded training data is unavailable.",
                    "method": "anchor",
                }

            prediction_budget = 8000
            predictions_used = 0

            def bounded_predict_fn(rows):
                nonlocal predictions_used

                rows = np.asarray(rows)
                predictions_used += len(rows)

                if predictions_used > prediction_budget:
                    raise RuntimeError("Anchor prediction budget exceeded")

                output = np.asarray(predict_fn(rows))

                if output.ndim == 2:
                    return np.argmax(output, axis=1)

                return output.reshape(-1)

            try:
                explainer = AnchorTabularExplainer(
                    class_names=class_names,
                    feature_names=feature_names,
                    train_data=encoded_training,
                    categorical_names=categorical_names,
                )

                explanation = explainer.explain_instance(
                    encoded_instance[0],
                    bounded_predict_fn,
                    threshold=threshold,
                    max_anchor_size=5,
                    batch_size=20,
                    beam_size=2,
                    tau=0.2,
                    delta=0.2,
                    coverage_samples=300,
                    stop_on_first=True,
                    min_samples_start=100,
                    max_lucb_iterations=20,
                    max_precision_samples=600
                )

                rules = [
                    str(rule) for rule in explanation.get("names", [])
                ]

                precisions = explanation.get("precision", [])
                coverages = explanation.get("coverage", [])

                precision = (
                    float(precisions[-1])
                    if len(precisions)
                    else float(explanation.get("all_precision", 0.0))
                )

                coverage = (
                    float(coverages[-1])
                    if len(coverages)
                    else 1.0
                )

                anchor_features = list(
                    dict.fromkeys(
                        feature_names[int(idx)]
                        for idx in explanation.get("feature", [])
                        if 0 <= int(idx) < len(feature_names)
                    )
                )

                meets_threshold = bool(rules) and precision >= threshold

                return {
                    "current_prediction": current_prediction,
                    "model_type": "classifier",
                    "method": "anchor",
                    "search_mode": "bounded",
                    "meets_threshold": meets_threshold,
                    "anchor_rules": rules if meets_threshold else [],
                    "candidate_rules": [] if meets_threshold else rules,
                    "precision": round(precision, 4),
                    "coverage": round(coverage, 4),
                    "stable_features": (
                        [
                            {
                                "feature": name,
                                "status": "anchor_condition",
                            }
                            for name in anchor_features
                        ]
                        if meets_threshold
                        else []
                    ),
                    "sensitive_features": [],
                    "threshold": threshold,
                    "prediction_evaluations": predictions_used,
                    "warning": (
                        None
                        if meets_threshold
                        else "Bounded Anchor search completed, but no rule "
                             "met the requested precision threshold."
                    ),
                }

            except Exception as anchor_error:
                result = self._bounded_stability_fallback(
                    model, instance, feature_names, frame, threshold
                )

                result["warning"] = (
                    f"Anchor search unavailable "
                    f"({type(anchor_error).__name__}: {anchor_error}); "
                    "used bounded empirical rule search."
                )

                return result

        except Exception as exc:
            return {
                "error": f"Anchor stability analysis failed: {exc}",
                "method": "anchor",
            }

    def _bounded_stability_fallback(
        self,
        model: Any,
        instance: dict,
        feature_names: list[str],
        training_df: Any,
        threshold: float = 0.85,
    ) -> dict:
        """Finite empirical search for prediction-preserving conditions."""
        import numpy as np
        import pandas as pd

        sample = training_df[feature_names].sample(
            n=min(400, len(training_df)),
            random_state=42,
        ).copy()

        original = model.predict(
            pd.DataFrame([instance], columns=feature_names)
        )[0]

        prediction = loader.prediction_label(model, original)

        matches = np.asarray(
            model.predict(sample) == original,
            dtype=bool,
        )

        active = np.ones(len(sample), dtype=bool)
        remaining = list(feature_names)
        chosen = []

        for _ in range(min(3, len(feature_names))):
            if active.any() and float(matches[active].mean()) >= threshold:
                break

            best = None

            for name in remaining:
                column = sample[name]
                value = instance[name]

                if pd.api.types.is_numeric_dtype(column):
                    numeric = pd.to_numeric(column, errors="coerce")
                    center = float(value)

                    distance = float(
                        max(
                            numeric.quantile(0.75)
                            - numeric.quantile(0.25),
                            1e-6,
                        )
                    )

                    mask = (
                        (numeric - center).abs() <= distance * 0.5
                    ).to_numpy()

                    description = f"{name} near {value}"

                else:
                    mask = (
                        column.astype(str) == str(value)
                    ).to_numpy()

                    description = f"{name} = {value}"

                selected = active & mask

                if selected.sum() < 5:
                    continue

                precision = float(matches[selected].mean())
                score = (precision, int(selected.sum()))

                if best is None or score > best[0]:
                    best = (score, name, mask, description)

            if best is None:
                break

            _, name, mask, description = best

            active &= mask
            chosen.append((name, description))
            remaining.remove(name)

        tested = int(active.sum())

        return {
            "current_prediction": prediction,
            "model_type": "classifier",
            "method": "empirical_anchor_fallback",
            "anchor_rules": [rule for _, rule in chosen],
            "precision": (
                round(float(matches[active].mean()), 4)
                if tested
                else 0.0
            ),
            "coverage": round(float(active.mean()), 4),
            "stable_features": [
                {
                    "feature": name,
                    "status": "empirical_condition",
                }
                for name, _ in chosen
            ],
            "sensitive_features": [],
            "threshold": threshold,
            "n_evaluated": len(sample),
            "n_rule_matches": tested,
        }

    def stability_search(
        self,
        model: Any,
        instance: dict,
        tolerance: float = 0.3,
        prediction_tolerance: float = 0.05,
        n_samples: int = 30,
        feature_names: list[str] | None = None,
        training_data: Any = None,
    ) -> dict:
        """Use Anchor for tabular classifier stability analysis."""

        if not hasattr(model, "classes_"):
            return {
                "error": (
                    "explain_how_to_still_be_this supports "
                    "classification models only."
                )
            }

        if training_data is None:
            return {
                "error": "Training data is required for Anchor stability analysis.",
                "method": "anchor",
            }

        feature_names = feature_names or list(instance.keys())

        return self._anchor_stability_search(
            model=model,
            instance=instance,
            feature_names=feature_names,
            training_data=training_data,
        )
