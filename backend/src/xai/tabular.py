"""Tabular explainer: SHAP (Tree/Linear/Kernel) and LIME."""

from typing import Any

from src.xai.base import ExplainerBase


class TabularExplainer(ExplainerBase):
    """Dispatches to the correct SHAP explainer or falls back to LIME."""

    _LABEL_COLUMNS = {"target", "label", "labels", "class", "classes", "outcome", "y"}

    # ------------------------------------------------------------------
    # Local explanation
    # ------------------------------------------------------------------

    def explain(
        self,
        model: Any,
        instance: dict | list[dict],
        training_data: Any = None,
        method: str = "auto",
        feature_names: list[str] | None = None,
        **kwargs,
    ) -> dict:
        """Return local explanation for a single instance.

        Args:
            model: Sklearn-compatible classifier.
            instance: Dict of feature_name -> value, or list of one.
            training_data: numpy/pandas training data (for Kernel/Linear SHAP).
            method: "auto", "shap", or "lime".
            feature_names: List of feature names in column order.

        Returns:
            Dict with keys: method, feature_importances, expected_value,
            predicted_label, plot_json, error (str|None).
        """
        if isinstance(instance, list):
            instance = instance[0] if len(instance) == 1 else instance

        try:
            import numpy as np
            import pandas as pd

            instance = self._normalize_instance(instance, feature_names, model)
            feature_names = self._normalize_feature_names(feature_names, instance, model)

            instance_df = pd.DataFrame(
                [instance] if isinstance(instance, dict) else instance,
                columns=feature_names,
            )

            # Get prediction info
            raw_pred = model.predict(instance_df)[0]
            if hasattr(model, "classes_") and model.classes_ is not None:
                predicted_label = str(model.classes_[int(raw_pred)])
            else:
                predicted_label = str(raw_pred)

            # LIME path — works without training data
            if method == "lime":
                return self._lime_explain(
                    model, instance_df, feature_names, predicted_label
                )

            # SHAP path
            result = self._shap_explain(
                model, instance_df, training_data, feature_names, predicted_label
            )

            # If SHAP fails, try LIME as fallback
            if "error" in result and method == "auto":
                return self._lime_explain(
                    model, instance_df, feature_names, predicted_label
                )

            return result

        except Exception as exc:
            return {"error": f"Explanation failed: {exc}", "method": method}

    # ------------------------------------------------------------------
    # Global explanation
    # ------------------------------------------------------------------

    def global_explain(
        self,
        model: Any,
        training_data: Any,
        feature_names: list[str] | None = None,
        **kwargs,
    ) -> dict:
        """Return global feature importance across all training data.

        Uses SHAP mean |value| for global ranking, or falls back to
        model.feature_importances_ if available.
        """
        err = self._check_training_data(training_data)
        if err is not None:
            # Fallback: try model.feature_importances_
            if hasattr(model, "feature_importances_"):
                return self._feature_importance_fallback(model, feature_names)
            return err

        try:
            import numpy as np

            explainer = self._select_shap_explainer(model, training_data, feature_names)
            shap_values = explainer.shap_values(training_data)

            mean_abs = self._mean_absolute_shap_values(
                shap_values, feature_names, model
            )

            importance = sorted(
                [
                    {
                        "feature": feature_names[i] if feature_names else f"feature_{i}",
                        "importance": float(mean_abs[i]),
                    }
                    for i in range(len(mean_abs))
                ],
                key=lambda x: x["importance"],
                reverse=True,
            )

            # Build Plotly horizontal bar chart
            plot_json = self._build_global_plot_json(importance)

            return {
                "method": "shap_global",
                "feature_importances": {
                    item["feature"]: item["importance"] for item in importance
                },
                "top_features": importance,
                "plot_json": plot_json,
            }

        except Exception as exc:
            # Fallback to model.feature_importances_ if SHAP fails
            if hasattr(model, "feature_importances_"):
                return self._feature_importance_fallback(model, feature_names)
            return {"error": f"Global explanation failed: {exc}"}

    # ------------------------------------------------------------------
    # Contrastive explanation (for explain_why_not)
    # ------------------------------------------------------------------

    def contrastive_explain(
        self,
        model: Any,
        instance: dict,
        expected_label: str,
        training_data: Any = None,
        feature_names: list[str] | None = None,
        class_labels: list[str] | None = None,
    ) -> dict:
        """Contrastive explanation: why expected_label was NOT predicted.

        Runs SHAP for the predicted class and the expected class, then
        separates features into opposing (push toward expected) and
        supporting (push toward actual).

        Args:
            model: Sklearn classifier.
            instance: Single-instance feature dict.
            expected_label: The label the user expected.
            training_data: Required for Kernel/Linear SHAP.
            feature_names: Ordered feature names.
            class_labels: String class labels from ModelRecord.classes.
                          Used for matching expected_label to class indices.

        Returns:
            Dict with actual_prediction, expected_label,
            opposing_features, supporting_features.
        """
        """Contrastive explanation: why expected_label was NOT predicted.

        Runs SHAP for the predicted class and the expected class, then
        separates features into opposing (push toward expected) and
        supporting (push toward actual).

        Args:
            model: Sklearn classifier.
            instance: Single-instance feature dict.
            expected_label: The label the user expected.
            training_data: Required for Kernel/Linear SHAP.
            feature_names: Ordered feature names.

        Returns:
            Dict with actual_prediction, expected_label,
            opposing_features, supporting_features.
        """
        import numpy as np
        import pandas as pd

        try:
            instance = self._normalize_instance(instance, feature_names, model)
            feature_names = self._normalize_feature_names(feature_names, instance, model)

            instance_df = pd.DataFrame(
                [instance], columns=feature_names
            )
            raw_pred = model.predict(instance_df)[0]
            # Use class_labels if provided (string names), else fall back to model.classes_
            display_labels = class_labels or (
                [str(c) for c in model.classes_]
                if hasattr(model, "classes_") and model.classes_ is not None
                else None
            )
            actual_label = (
                display_labels[int(raw_pred)]
                if display_labels is not None and int(raw_pred) < len(display_labels)
                else str(raw_pred)
            )

            if actual_label == expected_label:
                return {
                    "actual_prediction": actual_label,
                    "expected_label": expected_label,
                    "opposing_features": [],
                    "supporting_features": [],
                    "note": "The actual prediction already matches the expected label.",
                }

            # Resolve class indices — match expected_label against display_labels first
            if display_labels is not None:
                try:
                    expected_idx = display_labels.index(expected_label)
                except ValueError:
                    return {"error": f"Expected label '{expected_label}' not found in model classes: {display_labels}"}
            else:
                return {"error": "Model has no classes_ attribute — contrastive explanation requires named classes."}

            actual_idx = int(raw_pred)

            # Run SHAP to get per-class contributions
            background = training_data if training_data is not None else None
            explainer = self._select_shap_explainer(model, background, feature_names)

            shap_values = explainer.shap_values(instance_df)

            # tree_shap returns a list of arrays for multi-class; binary returns a single array.
            shap_expected = None
            shap_actual = None
            ev = explainer.expected_value

            if isinstance(shap_values, list) and len(shap_values) > 1:
                # Multi-class: list of arrays, each (n_instances, n_features)
                if expected_idx < len(shap_values):
                    shap_expected = np.array(shap_values[expected_idx]).flatten()
                if actual_idx < len(shap_values):
                    shap_actual = np.array(shap_values[actual_idx]).flatten()
            elif isinstance(shap_values, list) and len(shap_values) == 1:
                # Binary with list wrapper
                shap_actual = np.array(shap_values[0]).flatten()
                shap_expected = -shap_actual
            else:
                # Binary — single array
                shap_actual = np.array(shap_values).flatten()
                shap_expected = -shap_actual

            if shap_expected is None or shap_actual is None:
                return {"error": "Could not extract SHAP values for the requested classes."}

            opposing = []
            supporting = []
            for i, fname in enumerate(feature_names or [f"feature_{i}" for i in range(len(shap_actual))]):
                val = float(instance_df.iloc[0, i])
                # A feature "opposes" expected_label if its SHAP value for expected is
                # negative (pushing away from expected class)
                exp_shap = float(shap_expected[i])
                if exp_shap < 0:
                    opposing.append({
                        "feature": fname,
                        "value": val,
                        "expected_class_shap": round(exp_shap, 4),
                        "actual_class_shap": round(float(shap_actual[i]), 4),
                    })
                else:
                    supporting.append({
                        "feature": fname,
                        "value": val,
                        "expected_class_shap": round(exp_shap, 4),
                        "actual_class_shap": round(float(shap_actual[i]), 4),
                    })

            opposing.sort(key=lambda x: abs(x["expected_class_shap"]), reverse=True)
            supporting.sort(key=lambda x: abs(x["expected_class_shap"]), reverse=True)

            return {
                "actual_prediction": actual_label,
                "expected_label": expected_label,
                "opposing_features": opposing,
                "supporting_features": supporting,
                "method": "shap_contrastive",
            }

        except Exception as exc:
            return {"error": f"Contrastive explanation failed: {exc}"}

    # ------------------------------------------------------------------
    # SHAP internals
    # ------------------------------------------------------------------

    def _select_shap_explainer(
        self, model: Any, background: Any, feature_names: list[str] | None
    ) -> Any:
        """Select SHAP explainer based on model type."""
        import shap

        module = type(model).__module__

        # Tree-based: DecisionTree, RandomForest, GradientBoosting, XGBoost, LightGBM
        if (
            "tree" in module
            or "forest" in module
            or hasattr(model, "estimators_")
            or hasattr(model, "tree_")
        ):
            return shap.TreeExplainer(model)

        # Linear: LogisticRegression, LinearSVC
        if hasattr(model, "coef_"):
            return shap.LinearExplainer(model, background)

        # Kernel fallback for any other model
        sample = self._get_background_sample(background, n=100)
        predict_fn = (
            model.predict_proba if hasattr(model, "predict_proba") else model.predict
        )
        return shap.KernelExplainer(predict_fn, sample)

    def _shap_explain(
        self,
        model: Any,
        instance_df: Any,
        training_data: Any,
        feature_names: list[str] | None,
        predicted_label: str,
    ) -> dict:
        """Run SHAP local explanation."""
        import shap
        import numpy as np

        # TreeExplainer doesn't need background data
        module = type(model).__module__
        needs_background = not (
            "tree" in module
            or "forest" in module
            or hasattr(model, "estimators_")
            or hasattr(model, "tree_")
        )

        if needs_background and training_data is None:
            return {
                "error": (
                    "Training data required for SHAP Kernel/Linear explainer. "
                    "Upload via POST /upload/training-data, or use method='lime'."
                ),
                "method": "shap",
            }

        background = training_data if training_data is not None else None
        explainer = self._select_shap_explainer(model, background, feature_names)
        shap_values = explainer.shap_values(instance_df)

        # Determine expected value
        expected_value = explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            # Multi-class: pick the class index matching the prediction.
            raw_prediction = model.predict(instance_df)[0]
            pred_idx = self._prediction_class_index(model, raw_prediction)
            sv_for_class = self._select_shap_feature_values(
                shap_values,
                feature_names,
                pred_idx,
                model,
            )
            ev = float(expected_value[pred_idx])
        else:
            sv_for_class = np.array(shap_values)[0]
            ev = float(expected_value)

        # Build ordered contributions
        contributions = []
        for i, fname in enumerate(feature_names or [f"feature_{i}" for i in range(len(sv_for_class))]):
            contributions.append(
                {
                    "feature": fname,
                    "value": float(instance_df.iloc[0, i]) if hasattr(instance_df, "iloc") else 0,
                    "shap_value": float(sv_for_class[i]),
                }
            )
        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        top_positive = [c for c in contributions if c["shap_value"] >= 0][:5]
        top_negative = [c for c in contributions if c["shap_value"] < 0][:5]

        # Build Plotly bar chart
        plot_json = self._build_local_plot_json(contributions, predicted_label)

        return {
            "method": "shap",
            "predicted_label": predicted_label,
            "expected_value": ev,
            "feature_importances": {c["feature"]: c["shap_value"] for c in contributions},
            "top_positive": top_positive,
            "top_negative": top_negative,
            "plot_json": plot_json,
        }

    # ------------------------------------------------------------------
    # LIME fallback
    # ------------------------------------------------------------------

    def _lime_explain(
        self,
        model: Any,
        instance_df: Any,
        feature_names: list[str] | None,
        predicted_label: str,
    ) -> dict:
        """Run LIME tabular explanation (works without training data)."""
        try:
            import numpy as np
            from lime.lime_tabular import LimeTabularExplainer

            # Create synthetic training data for LIME
            n_features = instance_df.shape[1] if hasattr(instance_df, "shape") else len(feature_names or [])
            synthetic_data = np.random.randn(100, n_features)
            feature_names = feature_names or [f"feature_{i}" for i in range(n_features)]

            predict_fn = (
                model.predict_proba if hasattr(model, "predict_proba")
                else model.predict
            )

            explainer = LimeTabularExplainer(
                synthetic_data,
                feature_names=feature_names,
                class_names=getattr(model, "classes_", None),
                discretize_continuous=True,
            )

            exp = explainer.explain_instance(
                instance_df.values[0],
                predict_fn,
                num_features=len(feature_names),
            )

            # Build contributions from LIME weights
            lime_weights = dict(exp.as_list())
            contributions = []
            for fname in feature_names:
                weight = lime_weights.get(fname, 0.0)
                val = float(instance_df.iloc[0][fname]) if hasattr(instance_df, "iloc") else 0
                contributions.append(
                    {"feature": fname, "value": val, "shap_value": weight}
                )
            contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

            plot_json = self._build_local_plot_json(contributions, predicted_label)

            return {
                "method": "lime",
                "predicted_label": predicted_label,
                "feature_importances": {c["feature"]: c["shap_value"] for c in contributions},
                "top_positive": [c for c in contributions if c["shap_value"] >= 0][:5],
                "top_negative": [c for c in contributions if c["shap_value"] < 0][:5],
                "plot_json": plot_json,
            }

        except Exception as exc:
            return {"error": f"LIME explanation failed: {exc}", "method": "lime"}

    # ------------------------------------------------------------------
    # Plotly JSON builders
    # ------------------------------------------------------------------

    def _build_local_plot_json(
        self, contributions: list[dict], predicted_label: str
    ) -> dict:
        """Build Plotly-compatible figure dict for a local SHAP/LIME bar chart."""
        sorted_c = list(reversed(contributions))  # smallest at bottom
        return {
            "data": [
                {
                    "type": "bar",
                    "orientation": "h",
                    "y": [c["feature"] for c in sorted_c],
                    "x": [c["shap_value"] for c in sorted_c],
                    "marker": {
                        "color": [
                            "#22c55e" if c["shap_value"] >= 0 else "#ef4444"
                            for c in sorted_c
                        ]
                    },
                }
            ],
            "layout": {
                "title": f"Feature Contributions (predicted: {predicted_label})",
                "xaxis": {"title": "SHAP value"},
                "margin": {"l": 120, "r": 20, "t": 40, "b": 40},
                "height": max(300, len(contributions) * 30),
            },
        }

    def _build_global_plot_json(self, importance: list[dict]) -> dict:
        """Build Plotly-compatible figure dict for global feature importance."""
        rev = list(reversed(importance))
        return {
            "data": [
                {
                    "type": "bar",
                    "orientation": "h",
                    "y": [item["feature"] for item in rev],
                    "x": [item["importance"] for item in rev],
                    "marker": {"color": "steelblue"},
                }
            ],
            "layout": {
                "title": "Global Feature Importance (SHAP)",
                "xaxis": {"title": "Mean |SHAP value|"},
                "margin": {"l": 120, "r": 20, "t": 40, "b": 40},
                "height": max(300, len(importance) * 30),
            },
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _feature_importance_fallback(
        self, model: Any, feature_names: list[str] | None
    ) -> dict:
        """Fallback using model.feature_importances_ when SHAP global fails."""
        import numpy as np

        fi = model.feature_importances_
        importance = sorted(
            [
                {
                    "feature": feature_names[i] if feature_names else f"feature_{i}",
                    "importance": float(fi[i]),
                }
                for i in range(len(fi))
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )

        plot_json = self._build_global_plot_json(importance)

        return {
            "method": "feature_importances_",
            "feature_importances": {
                item["feature"]: item["importance"] for item in importance
            },
            "top_features": importance,
            "plot_json": plot_json,
        }

    def _normalize_instance(
        self,
        instance: dict | list[dict],
        feature_names: list[str] | None,
        model: Any,
    ) -> dict | list[dict]:
        """Remove label-like columns and keep only the model's input features."""
        if isinstance(instance, list):
            return [self._normalize_instance(item, feature_names, model) for item in instance]

        if not isinstance(instance, dict):
            return instance

        cleaned = dict(instance)
        model_feature_count = getattr(model, "n_features_in_", None)

        if feature_names:
            ordered_names = [
                name
                for name in feature_names
                if name.lower() not in self._LABEL_COLUMNS and name in cleaned
            ]
            if isinstance(model_feature_count, int) and model_feature_count > 0:
                ordered_names = ordered_names[:model_feature_count]
            return {name: cleaned[name] for name in ordered_names}

        for key in list(cleaned.keys()):
            if key.lower() in self._LABEL_COLUMNS:
                cleaned.pop(key, None)

        if isinstance(model_feature_count, int) and model_feature_count > 0 and len(cleaned) > model_feature_count:
            ordered_keys = list(cleaned.keys())[:model_feature_count]
            cleaned = {key: cleaned[key] for key in ordered_keys}

        return cleaned

    def _normalize_feature_names(
        self,
        feature_names: list[str] | None,
        instance: dict | list[dict],
        model: Any,
    ) -> list[str] | None:
        """Drop label-like columns from the feature-name list."""
        if feature_names is None:
            return None

        model_feature_count = getattr(model, "n_features_in_", None)
        cleaned_names = [
            name
            for name in feature_names
            if name.lower() not in self._LABEL_COLUMNS
        ]

        if isinstance(instance, dict):
            cleaned_names = [name for name in cleaned_names if name in instance]

        if isinstance(model_feature_count, int) and model_feature_count > 0:
            cleaned_names = cleaned_names[:model_feature_count]

        return cleaned_names

    def _get_background_sample(self, data: Any, n: int = 100) -> Any:
        """Subsample background data for KernelExplainer."""
        import numpy as np

        if hasattr(data, "shape") and len(data) > n:
            indices = np.random.choice(len(data), n, replace=False)
            return data[indices]
        return data

    def _prediction_class_index(self, model: Any, raw_prediction: Any) -> int:
        """Resolve the class index for a predicted label."""
        classes = getattr(model, "classes_", None)
        if classes is None:
            try:
                return int(raw_prediction)
            except (TypeError, ValueError):
                return 0

        class_list = list(classes)
        try:
            return class_list.index(raw_prediction)
        except ValueError:
            try:
                index = int(raw_prediction)
            except (TypeError, ValueError):
                return 0
            return index if 0 <= index < len(class_list) else 0

    def _select_shap_feature_values(
        self,
        shap_values: Any,
        feature_names: list[str] | None,
        class_index: int,
        model: Any,
    ) -> Any:
        """Normalize SHAP output to a 1D feature vector for one class."""
        import numpy as np

        feature_count = len(feature_names) if feature_names else None
        values = np.array(shap_values)

        if isinstance(shap_values, list):
            class_index = min(class_index, len(shap_values) - 1)
            class_values = np.array(shap_values[class_index])
            return class_values[0] if class_values.ndim > 1 else class_values

        if values.ndim == 2:
            return values[0]

        if values.ndim == 3:
            if feature_count is not None:
                if values.shape[1] == feature_count and values.shape[2] > class_index:
                    return values[0, :, class_index]
                if values.shape[2] == feature_count:
                    if values.shape[0] > class_index:
                        return values[class_index, 0, :]
                    if values.shape[1] > class_index:
                        return values[0, class_index, :]

            classes = getattr(model, "classes_", None)
            if classes is not None:
                class_count = len(classes)
                if values.shape[0] == class_count:
                    return values[class_index, 0, :]
                if values.shape[2] == class_count:
                    return values[0, :, class_index]

        return values.reshape(-1)

    def _mean_absolute_shap_values(
        self,
        shap_values: Any,
        feature_names: list[str] | None,
        model: Any,
    ) -> Any:
        """Normalize SHAP output to a 1D feature-importance vector."""
        import numpy as np

        feature_count = len(feature_names) if feature_names else None

        if isinstance(shap_values, list):
            class_importances = []
            for value in shap_values:
                arr = np.array(value)
                class_importances.append(np.mean(np.abs(arr), axis=0))
            return np.mean(class_importances, axis=0)

        values = np.array(shap_values)
        if values.ndim == 2:
            return np.mean(np.abs(values), axis=0)

        if values.ndim == 3:
            if feature_count is not None:
                if values.shape[1] == feature_count:
                    return np.mean(np.abs(values), axis=(0, 2))
                if values.shape[2] == feature_count:
                    return np.mean(np.abs(values), axis=(0, 1))

            classes = getattr(model, "classes_", None)
            if classes is not None:
                class_count = len(classes)
                if values.shape[0] == class_count:
                    return np.mean(np.abs(values), axis=(0, 1))
                if values.shape[2] == class_count:
                    return np.mean(np.abs(values), axis=(0, 2))

        return np.mean(np.abs(values), axis=0)