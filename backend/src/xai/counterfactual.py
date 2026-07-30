"""Counterfactual explainer: DiCE wrapper with synthetic fallback."""

from typing import Any

from src.xai.base import ExplainerBase
from src.xai.tabular import TabularExplainer
from src.models import loader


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

    def stability_search(
        self,
        model: Any,
        instance: dict,
        tolerance: float = 0.3,
        n_samples: int = 200,
        feature_names: list[str] | None = None,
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

        if isinstance(instance, dict):
            instance = [instance]

        fnames = feature_names or list(instance[0].keys())
        instance_arr = np.array([[
            inst.get(fn, 0) for fn in fnames
        ] for inst in instance])

        current_pred = model.predict(instance_arr)[0]
        current_label = (
            str(model.classes_[int(current_pred)])
            if hasattr(model, "classes_") and model.classes_ is not None
            else str(current_pred)
        )

        stable = []
        sensitive = []

        for i, fname in enumerate(fnames):
            flipped = 0
            for _ in range(n_samples):
                perturbed = instance_arr[0].copy()
                delta = abs(
                    perturbed[i]) * tolerance if abs(perturbed[i]) > 0 else tolerance
                perturbed[i] += np.random.uniform(-delta, delta)
                pred = model.predict(perturbed.reshape(1, -1))[0]
                if int(pred) != int(current_pred):
                    flipped += 1

            flip_rate = flipped / n_samples
            entry = {
                "feature": fname,
                "original_value": float(instance_arr[0][i]),
                "flip_rate": round(flip_rate, 4),
                "tolerance": tolerance,
            }
            if flip_rate == 0:
                stable.append(entry)
            else:
                sensitive.append(entry)

        return {
            "current_prediction": current_label,
            "stable_features": stable,
            "sensitive_features": sorted(sensitive, key=lambda x: x["flip_rate"], reverse=True),
        }
