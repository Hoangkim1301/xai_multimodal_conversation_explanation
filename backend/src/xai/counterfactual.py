"""Counterfactual explainer: DiCE wrapper with synthetic fallback."""

from typing import Any

from src.xai.base import ExplainerBase
from src.xai.tabular import TabularExplainer
from src.models import loader
from src.xai.anchor_tabular import AnchorTabularExplainer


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
                # Use last column as target
                df = df.rename(columns={df.columns[-1]: "target"})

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

            query_instance = pd.DataFrame([instance])
            cf = exp.generate_counterfactuals(
                query_instance,
                total_CFs=n_cf,
                desired_class=target_class,
                num_local_d_step=total_steps,
            )

            cf_df = cf.counterfactuals[0] if cf.counterfactuals else pd.DataFrame(
            )

            counterfactuals = []
            feature_cols = [c for c in cf_df.columns if c not in ("target",)]
            for _, row in cf_df.iterrows():
                changes = {}
                for fname in feature_cols:
                    if fname in instance:
                        orig = float(instance[fname])
                        new_val = float(row[fname])
                        diff = round(new_val - orig, 4)
                        if abs(diff) > 1e-6:
                            changes[fname] = {
                                "original": orig,
                                "counterfactual": new_val,
                                "difference": diff,
                            }
                if changes:
                    pred = str(row.get("target", ""))
                    counterfactuals.append(
                        {"feature_changes": changes, "predicted_label": pred}
                    )

            return {
                "original_prediction": current_label,
                "target_label": target_class,
                "counterfactuals": counterfactuals[:n_cf],
                "n_found": len(counterfactuals),
                "method": "dice",
                "data_source": "real",
                "warning": None,
            }

        except ImportError:
            return None
        except Exception:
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
                train_df = pd.DataFrame(training_data, columns=feature_names)

            train_df = train_df.loc[:, [
                f for f in feature_names if f in train_df.columns]]

            for fname in feature_names:
                if fname in train_df.columns:
                    values = [
                        value
                        for value in train_df[fname].dropna().unique().tolist()
                        if str(value) != str(instance.get(fname))
                    ]
                    if values:
                        candidate_values[fname] = values[:20]

        # If no training data is available, only try small numeric perturbations.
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

                if pred_label == target_class:
                    results.append({
                        "feature_changes": {
                            fname: {
                                "original": instance.get(fname),
                                "counterfactual": new_value,
                                "difference": None,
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
                            "data_source": "training_data_values" if training_data is not None else "synthetic",
                            "warning": None,
                        }

        # Try combinations of 2–3 feature changes.
        important_first = feature_names[:]
        random.shuffle(important_first)

        budget = 1000
        for _ in range(budget):
            candidate = dict(instance)
            changed_features = random.sample(
                important_first,
                k=min(random.choice([2, 3]), len(important_first)),
            )

            changes = {}
            for fname in changed_features:
                values = candidate_values.get(fname, [])
                if not values:
                    continue

                new_value = random.choice(values)
                if str(new_value) == str(instance.get(fname)):
                    continue

                candidate[fname] = new_value
                changes[fname] = {
                    "original": instance.get(fname),
                    "counterfactual": new_value,
                    "difference": None,
                }

            if not changes:
                continue

            key = tuple((f, str(candidate.get(f))) for f in feature_names)
            if key in tested:
                continue
            tested.add(key)

            candidate_df = pd.DataFrame([candidate], columns=feature_names)
            pred = model.predict(candidate_df)[0]
            pred_label = loader.prediction_label(model, pred)

            if pred_label == target_class:
                results.append({
                    "feature_changes": changes,
                    "predicted_label": pred_label,
                })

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
        """Use Anchor rules to explain classifier prediction stability."""
        import numpy as np
        import pandas as pd

        if training_data is None:
            return {
                "error": "Training data is required for Anchor stability analysis.",
                "method": "anchor",
            }

        try:
            instance_df = pd.DataFrame(
                [{name: instance[name] for name in feature_names}],
                columns=feature_names,
            )

            # Reuse our existing mixed categorical/numeric encoding logic.
            tabular_helper = TabularExplainer()

            prepared = tabular_helper._prepare_tabular_explanation_inputs(
                model,
                instance_df,
                training_data,
                feature_names,
            )

            encoded_instance = prepared["instance"]
            encoded_training = prepared["training_data"]
            categorical_names = prepared["categorical_names"]
            predict_fn = prepared["predict_fn"]

            if encoded_training is None:
                return {
                    "error": "Training data is required for Anchor stability analysis.",
                    "method": "anchor",
                }

            # Anchor needs class predictions, while our shared predict_fn
            # returns class probabilities for classifiers.
            def anchor_predict_fn(rows):
                output = np.asarray(predict_fn(rows))

                if output.ndim == 2:
                    return np.argmax(output, axis=1)

                return output.reshape(-1)

            class_names = [
                str(value)
                for value in getattr(model, "classes_", [])
            ]

            explainer = AnchorTabularExplainer(
                class_names=class_names,
                feature_names=feature_names,
                train_data=encoded_training,
                categorical_names=categorical_names,
            )

            explanation = explainer.explain_instance(
                encoded_instance[0],
                anchor_predict_fn,
                threshold=threshold,
            )

            raw_prediction = model.predict(instance_df)[0]
            current_prediction = loader.prediction_label(
                model,
                raw_prediction,
            )

            rules = [str(rule) for rule in explanation.get("names", [])]

            precision_values = explanation.get("precision", [])
            coverage_values = explanation.get("coverage", [])

            precision = (
                float(precision_values[-1])
                if precision_values
                else float(explanation.get("all_precision", 0.0))
            )

            coverage = (
                float(coverage_values[-1])
                if coverage_values
                else 1.0
            )

            anchor_features = explanation.get("feature", [])

            stable_features = []
            for feature_index in anchor_features:
                if 0 <= int(feature_index) < len(feature_names):
                    stable_features.append({
                        "feature": feature_names[int(feature_index)],
                        "status": "anchor_condition",
                    })

            return {
                "current_prediction": current_prediction,
                "model_type": "classifier",
                "method": "anchor",
                "anchor_rules": rules,
                "precision": round(precision, 4),
                "coverage": round(coverage, 4),
                "stable_features": stable_features,
                "sensitive_features": [],
                "threshold": threshold,
            }

        except Exception as exc:
            return {
                "error": f"Anchor stability analysis failed: {exc}",
                "method": "anchor",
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
        """Find features that can vary without changing the prediction.

        Perturbs each feature independently (within ±tolerance) and checks
        whether the prediction stays the same.

        Args:
            model: Sklearn classifier.
            instance: Feature name -> value dict.
            tolerance: Fractional perturbation range (e.g. 0.3 = ±30%).
            n_samples: Perturbation attempts per feature.
            feature_names: Ordered feature names.

        Returns:
            Dict with current_prediction, stable_features (features whose
            perturbation never flips the prediction), and
            sensitive_features (features that flip the prediction).
        """
        import numpy as np
        import pandas as pd

        is_classifier = hasattr(model, "classes_")

        if tolerance < 0:
            return {"error": "Tolerance must be zero or greater."}

        if prediction_tolerance < 0:
            return {
                "error": "Prediction tolerance must be zero or greater."
            }

        if n_samples < 1:
            return {"error": "n_samples must be at least 1."}

        if not isinstance(instance, dict):
            return {
                "error": (
                    "Tabular stability analysis requires the instance to be "
                    "a feature-name-to-value dictionary."
                )
            }

        fnames = feature_names or list(instance.keys())

        # Only retain features that are actually present in the instance.
        fnames = [name for name in fnames if name in instance]

        if not fnames:
            return {"error": "No valid input features were provided."}

        if is_classifier:
            return self._anchor_stability_search(
                model=model,
                instance=instance,
                feature_names=fnames,
                training_data=training_data,
            )

        instance_df = pd.DataFrame(
            [{name: instance[name] for name in fnames}],
            columns=fnames,
        )

        current_pred = model.predict(instance_df)[0]

        current_prediction = float(current_pred)

        # Keep training data as a DataFrame so we can obtain valid
        # categorical alternatives and observed numeric ranges.
        train_df = None

        if training_data is not None:
            if isinstance(training_data, pd.DataFrame):
                train_df = training_data.copy()
            else:
                train_df = pd.DataFrame(
                    training_data,
                    columns=fnames,
                )

            # Keep only actual input features and preserve their order.
            available_features = [
                name for name in fnames
                if name in train_df.columns
            ]

            train_df = train_df.loc[:, available_features]

        stable = []
        sensitive = []
        untested = []

        for fname in fnames:
            original_value = instance[fname]

            training_series = (
                train_df[fname]
                if train_df is not None and fname in train_df.columns
                else None
            )

            # Determine whether this feature is numeric or categorical.
            if training_series is not None:
                is_numeric = pd.api.types.is_numeric_dtype(training_series)
            else:
                is_numeric = (
                    isinstance(
                        original_value,
                        (int, float, np.integer, np.floating),
                    )
                    and not isinstance(original_value, bool)
                )

            flipping_values = []

            # --------------------------------------------------------------
            # Numeric feature
            # --------------------------------------------------------------
            if is_numeric:
                original_numeric = float(original_value)

                delta = (
                    abs(original_numeric) * tolerance
                    if original_numeric != 0
                    else tolerance
                )

                tested_min = original_numeric - delta
                tested_max = original_numeric + delta

                # Keep the tested range inside the observed training-data range.
                if training_series is not None:
                    observed_values = pd.to_numeric(
                        training_series,
                        errors="coerce",
                    ).dropna()

                    if not observed_values.empty:
                        tested_min = max(
                            tested_min,
                            float(observed_values.min()),
                        )
                        tested_max = min(
                            tested_max,
                            float(observed_values.max()),
                        )

                if tested_min > tested_max:
                    tested_min = original_numeric
                    tested_max = original_numeric

                sampled_values = np.random.uniform(
                    tested_min,
                    tested_max,
                    size=n_samples,
                )

                # Preserve integer features such as age and duration.
                is_integer_feature = (
                    isinstance(original_value, (int, np.integer))
                    and not isinstance(original_value, bool)
                )

                if is_integer_feature:
                    sampled_values = np.rint(sampled_values).astype(int)

                tested_values = []
                seen_values = set()

                for sampled_value in sampled_values:
                    value = (
                        sampled_value.item()
                        if hasattr(sampled_value, "item")
                        else sampled_value
                    )

                    value_key = str(value)

                    # Do not test the unchanged original value or duplicates.
                    if (
                        value_key == str(original_value)
                        or value_key in seen_values
                    ):
                        continue

                    seen_values.add(value_key)
                    tested_values.append(value)

                for value in tested_values:
                    candidate = dict(instance)
                    candidate[fname] = value

                    candidate_df = pd.DataFrame(
                        [candidate],
                        columns=fnames,
                    )

                    raw_prediction = model.predict(candidate_df)[0]
                    new_prediction = float(raw_prediction)

                    relative_change = abs(
                        new_prediction - current_prediction
                    ) / max(abs(current_prediction), 1e-9)

                    prediction_changed = (
                        relative_change > prediction_tolerance
                    )

                    if prediction_changed:
                        flipping_values.append(value)

                n_tested = len(tested_values)
                n_flipped = len(flipping_values)

                entry = {
                    "feature": fname,
                    "feature_type": "numeric",
                    "original_value": original_value,
                    "tested_min": round(float(tested_min), 4),
                    "tested_max": round(float(tested_max), 4),
                    "n_tested": n_tested,
                    "n_flipped": n_flipped,
                    "flip_rate": (
                        round(n_flipped / n_tested, 4)
                        if n_tested > 0
                        else 0.0
                    ),
                    "tolerance": tolerance,
                    "flipping_values": flipping_values[:10],
                }

    # --------------------------------------------------------------
    # Categorical feature
    # --------------------------------------------------------------
            else:
                if training_series is None:
                    entry = {
                        "feature": fname,
                        "feature_type": "categorical",
                        "original_value": original_value,
                        "tested_values": [],
                        "flipping_values": [],
                        "n_tested": 0,
                        "n_flipped": 0,
                        "tolerance": tolerance,
                        "flip_rate": 0.0,
                        "note": (
                            "No training data was available to determine "
                            "valid categorical alternatives."
                        ),
                    }
                else:
                    alternative_values = []

                    for observed_value in training_series.dropna().unique().tolist():
                        value = (
                            observed_value.item()
                            if hasattr(observed_value, "item")
                            else observed_value
                        )

                        if str(value) == str(original_value):
                            continue

                        alternative_values.append(value)

                    # Prevent an extremely large categorical search.
                    alternative_values = alternative_values[:20]

                    for value in alternative_values:
                        candidate = dict(instance)
                        candidate[fname] = value

                        candidate_df = pd.DataFrame(
                            [candidate],
                            columns=fnames,
                        )

                        raw_prediction = model.predict(candidate_df)[0]
                        new_prediction = float(raw_prediction)

                        relative_change = abs(
                            new_prediction - current_prediction
                        ) / max(abs(current_prediction), 1e-9)

                        prediction_changed = (
                            relative_change > prediction_tolerance
                        )

                        if prediction_changed:
                            flipping_values.append(value)

                    n_tested = len(alternative_values)
                    n_flipped = len(flipping_values)

                    entry = {
                        "feature": fname,
                        "feature_type": "categorical",
                        "original_value": original_value,
                        "tested_values": alternative_values,
                        "flipping_values": flipping_values,
                        "n_tested": n_tested,
                        "tolerance": tolerance,
                        "n_flipped": n_flipped,
                        "flip_rate": (
                            round(n_flipped / n_tested, 4)
                            if n_tested > 0
                            else 0.0
                        ),
                    }

            # Do not call a feature stable when no alternatives were tested.
            if entry["n_tested"] == 0:
                entry["status"] = "not_tested"
                untested.append(entry)
            elif entry["n_flipped"] == 0:
                entry["status"] = "stable_in_tested_range"
                stable.append(entry)
            else:
                entry["status"] = "sensitive_in_tested_range"
                sensitive.append(entry)

        return {
            "current_prediction": current_prediction,
            "model_type": "regressor",
            "prediction_tolerance": prediction_tolerance,
            "method": "perturbation_stability_search",
            "tolerance": tolerance,
            "n_samples_per_numeric_feature": n_samples,
            "stable_features": stable,
            "sensitive_features": sorted(
                sensitive,
                key=lambda item: item["flip_rate"],
                reverse=True,
            ),
            "untested_features": untested,
            "warning": (
                "Stability is based only on the tested one-feature-at-a-time "
                "perturbations. No observed prediction flip does not guarantee "
                "that every possible feature value would preserve the prediction."
            ),
        }
