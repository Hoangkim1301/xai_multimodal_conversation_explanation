"""Tabular explainer: SHAP (Tree/Linear/Kernel) and LIME."""

from typing import Any

from src.models import loader
from src.xai.base import ExplainerBase


class TabularExplainer(ExplainerBase):
    """Dispatches to the correct SHAP explainer or falls back to LIME."""

    _LABEL_COLUMNS = {"target", "label", "labels",
                      "class", "classes", "outcome", "y"}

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
            feature_names = self._normalize_feature_names(
                feature_names, instance, model)

            instance_df = pd.DataFrame(
                [instance] if isinstance(instance, dict) else instance,
                columns=feature_names,
            )

            # Get prediction info
            raw_pred = model.predict(instance_df)[0]
            predicted_label = loader.prediction_label(model, raw_pred)

            # LIME path — works without training data
            if method == "lime":
                return self._lime_explain(
                    model, instance_df, feature_names, predicted_label, training_data,
                )

            # SHAP path
            result = self._shap_explain(
                model, instance_df, training_data, feature_names, predicted_label
            )

            # If SHAP fails, try LIME as fallback
            if "error" in result and method == "auto":
                return self._lime_explain(
                    model, instance_df, feature_names, predicted_label, training_data,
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
            import pandas as pd

            # Keep/restore DataFrame because sklearn ColumnTransformer pipelines
            # often require column names.
            if isinstance(training_data, pd.DataFrame):
                training_df = training_data.copy()
            else:
                training_df = pd.DataFrame(
                    training_data, columns=feature_names)

            if feature_names is None:
                feature_names = list(training_df.columns)
            else:
                feature_names = [
                    name for name in feature_names if name in training_df.columns
                ]
                training_df = training_df.loc[:, feature_names]
          # Reuse the same categorical encoding/decoding logic as local_expl.
            instance_df = training_df.iloc[[0]]

            prepared = self._prepare_tabular_explanation_inputs(
                model,
                instance_df,
                training_df,
                feature_names,
            )

            encoded_training = prepared["training_data"]
            predict_fn = prepared["predict_fn"]
            feature_names = prepared["feature_names"]

            if encoded_training is None:
                return {
                    "error": "Training data required for global tabular explanation.",
                    "method": "shap_global",
                }

            # Limit rows so Kernel SHAP does not become too slow.
            background = self._get_background_sample(encoded_training, n=10)
            rows_to_explain = self._get_background_sample(
                encoded_training, n=5)

            explainer = self._select_shap_explainer(
                model,
                background,
                feature_names,
                predict_fn=predict_fn,
            )

            shap_values = explainer.shap_values(rows_to_explain)

            mean_abs = self._mean_absolute_shap_values(
                shap_values,
                feature_names,
                model,
            )

            importance = sorted(
                [
                    {
                        "feature": feature_names[i],
                        "importance": float(mean_abs[i]),
                    }
                    for i in range(min(len(mean_abs), len(feature_names)))
                ],
                key=lambda x: x["importance"],
                reverse=True,
            )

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

        Runs SHAP for the predicted class and expected class, then separates
        features into those opposing the expected prediction and those
        supporting it.
        """
        import numpy as np
        import pandas as pd

        try:
            # ----------------------------------------------------------
            # 1. Normalize input
            # ----------------------------------------------------------
            instance = self._normalize_instance(
                instance,
                feature_names,
                model,
            )

            feature_names = self._normalize_feature_names(
                feature_names,
                instance,
                model,
            )

            if not isinstance(instance, dict):
                return {
                    "error": (
                        "Contrastive explanation requires a single "
                        "tabular instance."
                    )
                }

            instance_df = pd.DataFrame(
                [instance],
                columns=feature_names,
            )

            # ----------------------------------------------------------
            # 2. Get actual prediction
            # ----------------------------------------------------------
            raw_pred = model.predict(instance_df)[0]

            actual_idx = loader.prediction_class_index(
                model,
                raw_pred,
            )

            # Prefer user-facing class labels stored in ModelRecord.
            if class_labels:
                display_labels = [str(c) for c in class_labels]

            elif (
                hasattr(model, "classes_")
                and model.classes_ is not None
            ):
                display_labels = [str(c) for c in model.classes_]

            else:
                return {
                    "error": (
                        "Model has no classes_ attribute — contrastive "
                        "explanation requires a classifier."
                    )
                }

            # Map actual class index to display label.
            if 0 <= actual_idx < len(display_labels):
                actual_label = display_labels[actual_idx]
            else:
                actual_label = loader.prediction_label(
                    model,
                    raw_pred,
                )

            # ----------------------------------------------------------
            # 3. Resolve expected class
            # ----------------------------------------------------------
            expected_idx = None

            for i, label in enumerate(display_labels):
                if str(label) == str(expected_label):
                    expected_idx = i
                    break

            # Case-insensitive fallback
            if expected_idx is None:
                normalized_expected = str(
                    expected_label
                ).strip().casefold()

                for i, label in enumerate(display_labels):
                    if str(label).strip().casefold() == normalized_expected:
                        expected_idx = i
                        break

            if expected_idx is None:
                return {
                    "error": (
                        f"Expected label '{expected_label}' not found "
                        f"in model classes: {display_labels}"
                    )
                }

            expected_display_label = display_labels[expected_idx]

            # Compare class indices rather than strings.
            if actual_idx == expected_idx:
                return {
                    "actual_prediction": actual_label,
                    "expected_label": expected_display_label,
                    "opposing_features": [],
                    "supporting_features": [],
                    "method": "shap_contrastive",
                    "note": (
                        "The actual prediction already matches "
                        "the expected label."
                    ),
                }

            # ----------------------------------------------------------
            # 4. Prepare input exactly like normal tabular SHAP/LIME
            # ----------------------------------------------------------
            prepared = self._prepare_tabular_explanation_inputs(
                model,
                instance_df,
                training_data,
                feature_names,
            )

            instance_for_explainer = prepared["instance"]
            background = prepared["training_data"]
            predict_fn = prepared["predict_fn"]
            feature_names = prepared["feature_names"]

            # ----------------------------------------------------------
            # 5. Determine whether SHAP needs training background
            # ----------------------------------------------------------
            module = type(model).__module__

            is_tree_model = (
                "tree" in module
                or "forest" in module
                or hasattr(model, "estimators_")
                or hasattr(model, "tree_")
            )

            if not is_tree_model and background is None:
                return {
                    "error": (
                        "Training data required for contrastive SHAP "
                        "with this model type."
                    ),
                    "method": "shap_contrastive",
                }

            # ----------------------------------------------------------
            # 6. Build SHAP explainer
            # ----------------------------------------------------------
            explainer = self._select_shap_explainer(
                model,
                background,
                feature_names,
                predict_fn=predict_fn,
            )

            shap_values = explainer.shap_values(
                instance_for_explainer
            )

            # ----------------------------------------------------------
            # 7. Extract SHAP values for BOTH classes correctly
            # ----------------------------------------------------------

            # Some binary SHAP explainers return only one feature vector.
            # That vector normally represents the positive/class-1 direction.
            if (
                isinstance(shap_values, list)
                and len(shap_values) == 1
                and len(display_labels) == 2
            ):
                positive_values = np.asarray(
                    shap_values[0]
                )

                if positive_values.ndim > 1:
                    positive_values = positive_values[0]

                shap_expected = (
                    positive_values
                    if expected_idx == 1
                    else -positive_values
                )

                shap_actual = (
                    positive_values
                    if actual_idx == 1
                    else -positive_values
                )

            else:
                values = np.asarray(shap_values)

                # Binary LinearExplainer-style output:
                # shape = (n_samples, n_features)
                if (
                    not isinstance(shap_values, list)
                    and values.ndim == 2
                    and len(display_labels) == 2
                ):
                    positive_values = values[0]

                    shap_expected = (
                        positive_values
                        if expected_idx == 1
                        else -positive_values
                    )

                    shap_actual = (
                        positive_values
                        if actual_idx == 1
                        else -positive_values
                    )

                else:
                    # Handles:
                    # old multiclass SHAP:
                    #     list[class] -> (samples, features)
                    #
                    # new SHAP:
                    #     (samples, features, classes)
                    #
                    # and other supported layouts.
                    shap_expected = self._select_shap_feature_values(
                        shap_values,
                        feature_names,
                        expected_idx,
                        model,
                    )

                    shap_actual = self._select_shap_feature_values(
                        shap_values,
                        feature_names,
                        actual_idx,
                        model,
                    )

            shap_expected = np.asarray(
                shap_expected,
                dtype=float,
            ).reshape(-1)

            shap_actual = np.asarray(
                shap_actual,
                dtype=float,
            ).reshape(-1)

            # Safety check
            if (
                len(shap_expected) < len(feature_names)
                or len(shap_actual) < len(feature_names)
            ):
                return {
                    "error": (
                        "Could not align SHAP values with "
                        "the model input features."
                    )
                }

            # ----------------------------------------------------------
            # 8. Separate opposing/supporting features
            # ----------------------------------------------------------
            opposing = []
            supporting = []

            for i, fname in enumerate(feature_names):
                value = self._json_safe_value(
                    instance_df.iloc[0][fname]
                )

                expected_shap = float(shap_expected[i])
                actual_shap = float(shap_actual[i])

                feature_result = {
                    "feature": fname,
                    "value": value,
                    "expected_class_shap": round(
                        expected_shap,
                        4,
                    ),
                    "actual_class_shap": round(
                        actual_shap,
                        4,
                    ),
                }

                # Negative SHAP for expected class:
                # pushes AWAY from expected prediction.
                if expected_shap < 0:
                    opposing.append(feature_result)

                # Positive SHAP for expected class:
                # supports expected prediction.
                else:
                    supporting.append(feature_result)

            opposing.sort(
                key=lambda x: abs(
                    x["expected_class_shap"]
                ),
                reverse=True,
            )

            supporting.sort(
                key=lambda x: abs(
                    x["expected_class_shap"]
                ),
                reverse=True,
            )

            return {
                "actual_prediction": actual_label,
                "expected_label": expected_display_label,
                "opposing_features": opposing,
                "supporting_features": supporting,
                "method": "shap_contrastive",
            }

        except Exception as exc:
            return {
                "error": (
                    f"Contrastive explanation failed: {exc}"
                )
            }

    # ------------------------------------------------------------------
    # SHAP internals
    # ------------------------------------------------------------------

    def _select_shap_explainer(
        self,
        model: Any,
        background: Any,
        feature_names: list[str] | None,
        predict_fn: Any | None = None,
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
        if predict_fn is None:
            def predict_fn(data):
                if hasattr(model, "predict_proba"):
                    return model.predict_proba(data)
                return model.predict(data)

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
        import numpy as np

        prepared = self._prepare_tabular_explanation_inputs(
            model, instance_df, training_data, feature_names
        )
        instance_for_explainer = prepared["instance"]
        background = prepared["training_data"]
        predict_fn = prepared["predict_fn"]

        # TreeExplainer doesn't need background data. Everything else needs a
        # numeric background matrix, which we build from the raw tabular data.
        module = type(model).__module__
        needs_background = not (
            "tree" in module
            or "forest" in module
            or hasattr(model, "estimators_")
            or hasattr(model, "tree_")
        )

        if needs_background and background is None:
            return {
                "error": (
                    "Training data required for SHAP Kernel/Linear explainer. "
                    "Upload via POST /upload/training-data, or use method='lime'."
                ),
                "method": "shap",
            }

        if needs_background:
            explainer = self._select_shap_explainer(
                model, background, feature_names, predict_fn=predict_fn
            )
            shap_values = explainer.shap_values(instance_for_explainer)
        else:
            import shap

            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(instance_for_explainer)

        # Determine expected value and extract the correct SHAP vector
        expected_value = explainer.expected_value
        is_regression = getattr(model, "classes_", None) is None

        if is_regression:
            # Regression has one continuous output, not class indices.
            ev = float(np.asarray(expected_value).reshape(-1)[0])
            sv_for_class = np.asarray(shap_values).reshape(
                -1, len(feature_names)
            )[0]

        elif isinstance(expected_value, (list, np.ndarray)):
            raw_prediction = model.predict(instance_df)[0]
            pred_idx = self._prediction_class_index(model, raw_prediction)

            sv_for_class = self._select_shap_feature_values(
                shap_values,
                feature_names,
                pred_idx,
                model,
            )
            ev = float(np.asarray(expected_value).reshape(-1)[pred_idx])

        else:
            sv_for_class = np.asarray(shap_values)[0]
            ev = float(expected_value)

        # Build ordered contributions
        contributions = []
        for i, fname in enumerate(feature_names or [f"feature_{i}" for i in range(len(sv_for_class))]):
            contributions.append(
                {
                    "feature": fname,
                    "value": (
                        self._json_safe_value(instance_df.iloc[0, i])
                        if hasattr(instance_df, "iloc")
                        else 0
                    ),
                    "shap_value": float(sv_for_class[i]),
                }
            )
        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        top_positive = [c for c in contributions if c["shap_value"] > 0][:5]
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
        training_data: Any = None,
    ) -> dict:
        """Run LIME tabular explanation (works without training data)."""
        try:
            import numpy as np
            from lime.lime_tabular import LimeTabularExplainer

            prepared = self._prepare_tabular_explanation_inputs(
                model, instance_df, training_data, feature_names
            )
            instance_for_explainer = prepared["instance"]
            background = prepared["training_data"]
            predict_fn = prepared["predict_fn"]
            categorical_features = prepared["categorical_features"]
            categorical_names = prepared["categorical_names"]
            feature_names = prepared["feature_names"]

            is_regression = not hasattr(
                model, "predict_proba") and not hasattr(model, "classes_")

            if background is None:
                if categorical_features:
                    return {
                        "error": (
                            "Training data required for tabular explanations with "
                            "categorical features. Upload via "
                            "POST /upload/training-data."
                        ),
                        "method": "lime",
                    }
                n_features = instance_for_explainer.shape[1]
                background = np.random.randn(100, n_features)

            explainer = LimeTabularExplainer(
                background,
                feature_names=feature_names,
                class_names=None if is_regression else getattr(
                    model, "classes_", None),
                categorical_features=categorical_features,
                categorical_names=categorical_names,
                discretize_continuous=True,
                mode="regression" if is_regression else "classification",
            )

            if is_regression:
                def lime_predict_fn(rows):
                    import numpy as np
                    return np.asarray(predict_fn(rows)).reshape(-1)

                exp = explainer.explain_instance(
                    instance_for_explainer[0],
                    lime_predict_fn,
                    num_features=len(feature_names),
                )
            else:
                exp = explainer.explain_instance(
                    instance_for_explainer[0],
                    predict_fn,
                    num_features=len(feature_names),
                )

            # Build contributions from LIME weights.
            if is_regression:
                lime_weights = dict(exp.as_map().get(
                    1, exp.as_map().get(0, [])))
            else:
                raw_prediction = model.predict(instance_df)[0]
                pred_idx = self._prediction_class_index(model, raw_prediction)
                lime_weights = dict(exp.as_map().get(pred_idx, []))
            contributions = []
            for i, fname in enumerate(feature_names):
                weight = float(lime_weights.get(i, 0.0))
                val = (
                    self._json_safe_value(instance_df.iloc[0][fname])
                    if hasattr(instance_df, "iloc")
                    else 0
                )
                contributions.append(
                    {"feature": fname, "value": val, "shap_value": weight}
                )
            contributions.sort(key=lambda x: abs(
                x["shap_value"]), reverse=True)

            plot_json = self._build_local_plot_json(
                contributions, predicted_label, method="lime")

            return {
                "method": "lime",
                "predicted_label": predicted_label,
                "feature_importances": {c["feature"]: c["shap_value"] for c in contributions},
                "top_positive": [c for c in contributions if c["shap_value"] > 0][:5],
                "top_negative": [c for c in contributions if c["shap_value"] < 0][:5],
                "plot_json": plot_json,
            }

        except Exception as exc:
            return {"error": f"LIME explanation failed: {exc}", "method": "lime"}

    # ------------------------------------------------------------------
    # Plotly JSON builders
    # ------------------------------------------------------------------

    def _build_local_plot_json(
        self, contributions: list[dict], predicted_label: str, method: str = "shap"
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
                "xaxis": {"title": "LIME weight" if method == "lime" else "SHAP value"},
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

    def _prepare_tabular_explanation_inputs(
        self,
        model: Any,
        instance_df: Any,
        training_data: Any,
        feature_names: list[str] | None,
    ) -> dict:
        """Encode mixed tabular data into a numeric matrix for SHAP/LIME."""
        import numpy as np
        import pandas as pd

        if not isinstance(instance_df, pd.DataFrame):
            instance_df = pd.DataFrame([instance_df], columns=feature_names)

        if feature_names is None:
            feature_names = list(instance_df.columns)
        else:
            feature_names = [
                name for name in feature_names if name in instance_df.columns]
            instance_df = instance_df.loc[:, feature_names]

        training_df = None
        if training_data is not None:
            if isinstance(training_data, pd.DataFrame):
                training_df = training_data.copy()
            else:
                training_df = pd.DataFrame(
                    training_data, columns=feature_names)
            training_df = training_df.loc[:, feature_names]

        column_specs: list[dict[str, Any]] = []
        for name in feature_names:
            instance_series = instance_df[name]
            training_series = (
                training_df[name] if training_df is not None and name in training_df.columns else None
            )

            if training_series is not None and pd.api.types.is_numeric_dtype(training_series):
                column_specs.append({"kind": "numeric"})
                continue
            if training_series is None and pd.api.types.is_numeric_dtype(instance_series):
                column_specs.append({"kind": "numeric"})
                continue

            source_series = training_series if training_series is not None else instance_series
            categories = [
                str(value)
                for value in pd.Series(source_series).dropna().astype(str).unique()
            ]
            if not categories:
                categories = [str(instance_series.iloc[0])]
            column_specs.append(
                {
                    "kind": "categorical",
                    "categories": categories,
                    "mapping": {label: idx for idx, label in enumerate(categories)},
                }
            )

        def encode_frame(frame: Any) -> pd.DataFrame:
            if frame is None:
                return None
            if not isinstance(frame, pd.DataFrame):
                frame = pd.DataFrame(frame, columns=feature_names)
            frame = frame.loc[:, feature_names]
            encoded = pd.DataFrame(index=frame.index)
            for name, spec in zip(feature_names, column_specs):
                if spec["kind"] == "categorical":
                    series = frame[name].astype(str)
                    encoded[name] = series.map(
                        spec["mapping"]).fillna(0).astype(float)
                else:
                    encoded[name] = (
                        pd.to_numeric(frame[name], errors="coerce").fillna(
                            0.0).astype(float)
                    )
            return encoded

        def decode_rows(encoded_rows: Any) -> pd.DataFrame:
            if isinstance(encoded_rows, pd.DataFrame):
                arr = encoded_rows.to_numpy(dtype=float, copy=False)
            else:
                arr = np.asarray(encoded_rows, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)

            decoded_rows = []
            for row in arr:
                decoded = {}
                for idx, name in enumerate(feature_names):
                    spec = column_specs[idx]
                    value = row[idx]
                    if spec["kind"] == "categorical":
                        categories = spec["categories"]
                        if not categories:
                            decoded[name] = ""
                            continue
                        code = int(round(float(value)))
                        code = max(0, min(code, len(categories) - 1))
                        decoded[name] = categories[code]
                    else:
                        decoded[name] = float(value)
                decoded_rows.append(decoded)
            return pd.DataFrame(decoded_rows, columns=feature_names)

        encoded_instance = encode_frame(instance_df)
        encoded_training = encode_frame(
            training_df) if training_df is not None else None

        categorical_features = [
            idx for idx, spec in enumerate(column_specs) if spec["kind"] == "categorical"
        ]
        categorical_names = {
            idx: spec["categories"]
            for idx, spec in enumerate(column_specs)
            if spec["kind"] == "categorical"
        }

        def predict_fn(encoded_rows: Any) -> Any:
            raw_df = decode_rows(encoded_rows)
            if hasattr(model, "predict_proba"):
                return model.predict_proba(raw_df)

            predictions = np.asarray(model.predict(raw_df))
            classes = getattr(model, "classes_", None)
            if classes is None:
                if predictions.ndim == 1:
                    return predictions[:, np.newaxis]
                return predictions

            probabilities = np.zeros(
                (len(predictions), len(classes)), dtype=float)
            for i, prediction in enumerate(predictions):
                probabilities[i, loader.prediction_class_index(
                    model, prediction)] = 1.0
            return probabilities

        return {
            "instance": encoded_instance.to_numpy(),
            "training_data": encoded_training.to_numpy() if encoded_training is not None else None,
            "feature_names": feature_names,
            "categorical_features": categorical_features,
            "categorical_names": categorical_names,
            "predict_fn": predict_fn,
        }

    def _json_safe_value(self, value: Any) -> Any:
        """Convert numpy scalars to plain Python values, keep strings intact."""
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                return value
        return value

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
            cleaned_names = [
                name for name in cleaned_names if name in instance]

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
        return loader.prediction_class_index(model, raw_prediction)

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
