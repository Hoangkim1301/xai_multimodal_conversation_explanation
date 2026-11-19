"""Counterfactual explainer: DiCE wrapper with synthetic fallback."""

from typing import Any

from src.xai.base import ExplainerBase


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
        if isinstance(instance, list):
            instance = instance[0] if len(instance) == 1 else instance

        try:
            import numpy as np

            instance_arr = np.array(
                [
                    [inst.get(fn, 0) for fn in feature_names]
                    for inst in ([instance] if isinstance(instance, dict) else instance)
                ]
            )

            current_pred = model.predict(instance_arr)[0]
            current_label = _prediction_label(model, current_pred)

            # Resolve target class
            if target_class is None:
                # Pick any class != current
                if hasattr(model, "classes_") and model.classes_ is not None:
                    other_classes = [c for c in model.classes_ if str(c) != current_label]
                    target_class = str(other_classes[0]) if other_classes else current_label
                else:
                    target_class = current_label

            # Try DiCE with real data first
            if training_data is not None:
                result = self._dice_counterfactual(
                    model,
                    instance,
                    target_class,
                    training_data,
                    feature_names,
                    total_steps,
                    n_cf,
                    current_label,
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
            import dice_ml
            import numpy as np  # noqa: F401 - verify optional dependency before DiCE path.
            import pandas as pd

            # Build DataFrame from training data
            if isinstance(training_data, pd.DataFrame):
                df = training_data.copy()
            else:
                cols = feature_names or [f"feature_{i}" for i in range(training_data.shape[1] - 1)]
                df = pd.DataFrame(training_data, columns=cols + ["target"])

            # Ensure target column exists
            if "target" not in df.columns:
                # Use last column as target
                df = df.rename(columns={df.columns[-1]: "target"})

            # Determine continuous features
            continuous_features = [
                col
                for col in df.columns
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

            cf_df = cf.counterfactuals[0] if cf.counterfactuals else pd.DataFrame()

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
                    counterfactuals.append({"feature_changes": changes, "predicted_label": pred})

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
    ) -> dict:
        """Generate counterfactuals by random perturbation when DiCE unavailable.

        Walks randomly in feature space toward the target class.
        Returns at most n_cf valid counterfactuals.
        Budget: 200x attempts per requested counterfactual.
        """
        import numpy as np

        if isinstance(instance, dict):
            instance = [instance]

        instance_arr = np.array([[inst.get(fn, 0) for fn in feature_names] for inst in instance])

        # Find target class index
        if hasattr(model, "classes_") and model.classes_ is not None:
            classes_list = [str(c) for c in model.classes_]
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
                        f"Target class '{target_class}' not found. Available: {classes_list}"
                    ),
                }
        else:
            target_value = int(target_class)

        results = []
        budget = n_cf * 200

        for _ in range(budget):
            if len(results) >= n_cf:
                break

            perturbed = instance_arr[0].copy()
            # Random perturbation — scale proportional to feature magnitude
            for i in range(len(feature_names)):
                scale = max(abs(perturbed[i]), 1.0)
                perturbed[i] += np.random.normal(0, 0.5 * scale)

            pred = model.predict(perturbed.reshape(1, -1))[0]

            if pred == target_value:
                changes = {}
                for i, fname in enumerate(feature_names):
                    orig = float(instance_arr[0][i])
                    new_val = float(perturbed[i])
                    diff = round(new_val - orig, 4)
                    if abs(diff) > 0.01:
                        changes[fname] = {
                            "original": orig,
                            "counterfactual": new_val,
                            "difference": diff,
                        }

                pred_label = _prediction_label(model, pred)
                results.append({"feature_changes": changes, "predicted_label": pred_label})

        if not results:
            return {
                "original_prediction": current_label,
                "target_label": target_class,
                "counterfactuals": [],
                "n_found": 0,
                "method": "synthetic",
                "data_source": "synthetic",
                "warning": (
                    "Could not find counterfactual within search budget. "
                    "Try a different target class."
                ),
            }

        return {
            "original_prediction": current_label,
            "target_label": target_class,
            "counterfactuals": results[:n_cf],
            "n_found": len(results),
            "method": "synthetic",
            "data_source": "synthetic",
            "warning": (
                "Counterfactuals generated via synthetic perturbation. "
                "Upload training data via POST /upload/training-data "
                "for higher-quality results."
            ),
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
        instance_arr = np.array([[inst.get(fn, 0) for fn in fnames] for inst in instance])

        current_pred = model.predict(instance_arr)[0]
        current_label = _prediction_label(model, current_pred)

        stable = []
        sensitive = []

        for i, fname in enumerate(fnames):
            flipped = 0
            for _ in range(n_samples):
                perturbed = instance_arr[0].copy()
                delta = abs(perturbed[i]) * tolerance if abs(perturbed[i]) > 0 else tolerance
                perturbed[i] += np.random.uniform(-delta, delta)
                pred = model.predict(perturbed.reshape(1, -1))[0]
                if pred != current_pred:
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
