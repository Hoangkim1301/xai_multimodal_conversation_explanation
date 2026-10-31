from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from simxai_eval.schema_io import find_scenario_path, load_scenario, load_suite

SCENARIOS_ROOT = Path("evaluation/scenarios")
CASES_ROOT = SCENARIOS_ROOT / "cases"
SUITES_ROOT = SCENARIOS_ROOT / "suites"

REGISTERED_MODELS = {
    "text_model",
    "german_credit_classifier_2",
    "sms_spam_text_classifier",
    "bike_count_random_forest_xai",
    "insurance_charges_regressor",
    "mnist_model_scripted",
    "world_cup_score_predictor",
    "heart-risk",
    "sentiment",
    "cifar10_eager_cnn",
    "mnist_kaggle_eager_cnn",
    "diabetes_model",
}
REQUIRED_DIFFICULTIES = {"basic", "standard", "complex", "adversarial"}
DIABETES_SCENARIOS = {
    "diabetes-basic-prediction-021",
    "diabetes-model-info-022",
    "diabetes-global-explanation-023",
    "diabetes-local-explanation-024",
    "diabetes-why-not-025",
    "diabetes-follow-up-why-026",
}


def _all_scenarios():
    return [load_scenario(path) for path in sorted(CASES_ROOT.glob("*.yaml"))]


def _registered_model_scenarios():
    # The text suite exercises its own uploaded text classifiers (standard/complex only),
    # which are outside the registered-model difficulty matrix checked here.
    return [scenario for scenario in _all_scenarios() if scenario.suite != "text"]


def _scenario_catalog_names(scenario) -> set[str]:
    return {fixture.catalog_name for fixture in scenario.setup.models}


def _load_manifest_scenarios(suite_name: str):
    manifest = load_suite(SUITES_ROOT / f"{suite_name}.yaml")
    return [
        load_scenario(find_scenario_path(CASES_ROOT, scenario_id))
        for scenario_id in manifest.scenario_ids
    ]


def test_registered_models_cover_every_difficulty() -> None:
    scenarios = _registered_model_scenarios()
    observed_models = set().union(*(_scenario_catalog_names(s) for s in scenarios))
    missing_models = REGISTERED_MODELS - observed_models
    unexpected_models = observed_models - REGISTERED_MODELS
    assert not missing_models and not unexpected_models, (
        f"registered-model coverage mismatch: missing={sorted(missing_models)}, "
        f"unexpected={sorted(unexpected_models)}"
    )

    difficulties_by_model: dict[str, set[str]] = defaultdict(set)
    for scenario in scenarios:
        for catalog_name in _scenario_catalog_names(scenario):
            difficulties_by_model[catalog_name].add(scenario.difficulty.value)

    missing = {
        model: sorted(REQUIRED_DIFFICULTIES - difficulties)
        for model, difficulties in difficulties_by_model.items()
        if REQUIRED_DIFFICULTIES - difficulties
    }
    assert not missing, f"missing (model, difficulty) coverage cells: {missing}"


def test_diabetes_suite_selects_all_existing_diabetes_scenarios() -> None:
    suite_path = SUITES_ROOT / "diabetes.yaml"
    assert suite_path.is_file(), "missing diabetes suite manifest"

    manifest = load_suite(suite_path)
    assert set(manifest.scenario_ids) == DIABETES_SCENARIOS
    assert len(manifest.scenario_ids) == len(DIABETES_SCENARIOS)


def test_extreme_suite_covers_all_registered_models() -> None:
    scenarios = _load_manifest_scenarios("extreme")
    observed_models = set().union(*(_scenario_catalog_names(s) for s in scenarios))
    missing_models = REGISTERED_MODELS - observed_models
    unexpected_models = observed_models - REGISTERED_MODELS
    assert not missing_models and not unexpected_models, (
        f"extreme-suite model coverage mismatch: missing={sorted(missing_models)}, "
        f"unexpected={sorted(unexpected_models)}"
    )


def test_registered_model_coverage_suite_is_complete() -> None:
    suite_path = SUITES_ROOT / "registered-model-coverage.yaml"
    assert suite_path.is_file(), "missing registered-model-coverage suite manifest"

    manifest = load_suite(suite_path)
    cases = [
        load_scenario(find_scenario_path(CASES_ROOT, scenario_id))
        for scenario_id in manifest.scenario_ids
    ]
    declared_case_ids = {
        scenario.id for scenario in _all_scenarios() if scenario.suite == manifest.name
    }
    assert len(manifest.scenario_ids) == 35
    assert set(manifest.scenario_ids) == declared_case_ids, (
        f"registered-model suite membership mismatch: "
        f"missing={sorted(declared_case_ids - set(manifest.scenario_ids))}, "
        f"unexpected={sorted(set(manifest.scenario_ids) - declared_case_ids)}"
    )
    assert all(case.suite == manifest.name for case in cases)
    assert all(case.difficulty.value in REQUIRED_DIFFICULTIES for case in cases)


def test_prediction_oracles_match_model_task_and_complete_inputs() -> None:
    for scenario in _registered_model_scenarios():
        aliases = {fixture.alias: fixture.catalog_name for fixture in scenario.setup.models}
        for expected_call in scenario.oracle.trajectory.required_calls:
            if expected_call.name != "get_prediction":
                continue

            catalog_name = aliases[expected_call.selected_model_id]
            profile = MODEL_PROFILES[catalog_name]
            assert profile["prediction_fact"], (
                f"prediction oracle is blocked for {catalog_name} without a verified input contract"
            )
            assert expected_call.turn_index is not None
            response_oracle = next(
                (
                    item
                    for item in scenario.oracle.response.turn_expectations
                    if item.turn_index == expected_call.turn_index
                    and item.source_tool == "get_prediction"
                ),
                None,
            )
            assert response_oracle is not None, (
                f"{scenario.id} lacks a prediction response oracle for turn "
                f"{expected_call.turn_index}"
            )
            fact_paths = set(response_oracle.required_fact_paths)
            specific_fact_required = profile["model_type"] == "regressor"
            assert profile["prediction_fact"] in fact_paths or (
                "payload" in fact_paths and not specific_fact_required
            ), (
                f"{scenario.id} must ground {catalog_name} predictions in "
                f"{profile['prediction_fact']}"
            )

            turn_spec = scenario.turns[expected_call.turn_index]
            if profile["input_kind"] == "image_attachment":
                assert turn_spec.user.attachments, (
                    f"{scenario.id} predicts an image without an attachment"
                )
            elif profile["input_kind"] == "text":
                assert any(
                    argument.path == "instance.text" for argument in expected_call.arguments
                ), f"{scenario.id} omits the text classifier input"
            elif profile["input_kind"] == "tabular":
                instance_argument = next(
                    (
                        argument
                        for argument in expected_call.arguments
                        if argument.path == "instance"
                    ),
                    None,
                )
                assert instance_argument is not None and isinstance(
                    instance_argument.expected, dict
                )
                missing_features = set(profile["feature_names"]) - set(instance_argument.expected)
                assert not missing_features, (
                    f"{scenario.id} omits {catalog_name} features: {sorted(missing_features)}"
                )


def test_new_coverage_calls_use_declared_models_and_valid_turns() -> None:
    new_extreme_ids = {
        "extreme-registered-tabular-classifiers-074",
        "extreme-registered-tabular-regressors-075",
        "extreme-registered-text-routing-076",
        "extreme-registered-image-routing-077",
    }
    scenarios = [
        scenario
        for scenario in _all_scenarios()
        if scenario.suite == "registered-model-coverage" or scenario.id in new_extreme_ids
    ]
    for scenario in scenarios:
        aliases = {fixture.alias for fixture in scenario.setup.models}
        calls = scenario.oracle.trajectory.required_calls
        assert scenario.budgets.max_tool_calls is not None
        assert scenario.budgets.max_tool_calls >= len(calls), scenario.id
        for expected_call in calls:
            assert expected_call.selected_model_id in aliases, (
                f"{scenario.id} selects undeclared model {expected_call.selected_model_id}"
            )
            assert expected_call.turn_index is not None
            assert expected_call.turn_index < len(scenario.turns)
        for response_oracle in scenario.oracle.response.turn_expectations:
            if response_oracle.source_tool is None:
                continue
            assert any(
                expected_call.name == response_oracle.source_tool
                and expected_call.turn_index == response_oracle.turn_index
                for expected_call in calls
            ), f"{scenario.id} has an unmatched source tool on turn {response_oracle.turn_index}"


def test_registered_extreme_cases_are_critical_multiturn_scenarios() -> None:
    scenarios = _load_manifest_scenarios("extreme")
    registered = [
        scenario for scenario in scenarios if scenario.id.startswith("extreme-registered-")
    ]
    expected_ids = {
        "extreme-registered-tabular-classifiers-074",
        "extreme-registered-tabular-regressors-075",
        "extreme-registered-text-routing-076",
        "extreme-registered-image-routing-077",
    }
    assert {scenario.id for scenario in registered} == expected_ids
    for scenario in registered:
        assert scenario.severity.value == "critical"
        assert scenario.difficulty.value == "adversarial"
        assert len(scenario.turns) > 1
        assert len(scenario.oracle.trajectory.required_calls) > 1


def test_declared_image_attachments_exist_and_match_image_model_profiles() -> None:
    for scenario in _registered_model_scenarios():
        image_models = {
            fixture.catalog_name
            for fixture in scenario.setup.models
            if MODEL_PROFILES[fixture.catalog_name]["modality"] == "image"
        }
        for attachment in scenario.setup.attachments:
            path = Path(attachment.path)
            assert path.parts[:3] == ("evaluation", "fixtures", "images")
            assert path.is_file(), f"missing image fixture: {attachment.path}"
            assert attachment.media_type == "image/png"
            assert image_models, f"{scenario.id} declares an image without an image model"
            assert all(MODEL_PROFILES[name]["image_preprocessing"] for name in image_models)
            if "cifar10-" in path.name:
                assert "cifar10_eager_cnn" in image_models
            if "mnist-digit-" in path.name:
                assert image_models & {"mnist_model_scripted", "mnist_kaggle_eager_cnn"}


CORE_INFORMATION_TOOLS = {
    "get_model_information",
    "get_data_information",
    "get_output_information",
}
ALL_XAI_TOOLS = {
    "get_prediction",
    "get_global_explanation",
    "get_local_explanation",
    "explain_why_not",
    "explain_how_to_be_that",
    "explain_how_to_still_be_this",
    "get_model_performance",
    "get_data_information",
    "get_model_information",
    "get_output_information",
}
CLASSIFIER_TOOLS = CORE_INFORMATION_TOOLS | {
    "get_prediction",
    "get_global_explanation",
    "get_local_explanation",
    "explain_why_not",
    "explain_how_to_be_that",
    "explain_how_to_still_be_this",
    "get_model_performance",
}

PROFILE_TOOL_CONTRACTS = {
    "tabular_classifier_with_data": {
        "supported_tools": CLASSIFIER_TOOLS,
        "not_applicable": {},
        "blocked_tools": {},
    },
    "tabular_classifier_unverified_input": {
        "supported_tools": CORE_INFORMATION_TOOLS,
        "not_applicable": {},
        "blocked_tools": {
            "get_prediction": "No feature schema or approved input is registered.",
            "get_global_explanation": "No training data or feature schema is registered.",
            "get_local_explanation": "A valid tabular instance is not known.",
            "explain_why_not": "A valid tabular instance is not known.",
            "explain_how_to_be_that": "A valid tabular instance is not known.",
            "explain_how_to_still_be_this": "A valid tabular instance is not known.",
            "get_model_performance": "No training data is registered.",
        },
    },
    "tabular_regressor": {
        "supported_tools": CORE_INFORMATION_TOOLS | {"get_prediction"},
        "not_applicable": {
            "get_model_performance": "The performance tool computes classification metrics only.",
            "explain_why_not": "Regression outputs are numeric, not expected class labels.",
            "explain_how_to_be_that": "Counterfactual target labels are classifier-specific.",
        },
        "blocked_tools": {
            "get_global_explanation": "Regression SHAP facts are not in scope.",
            "get_local_explanation": "Regression SHAP facts are not in scope.",
            "explain_how_to_still_be_this": "Numeric stability has no regression oracle.",
        },
    },
    "text_classifier_with_data": {
        "supported_tools": CLASSIFIER_TOOLS,
        "not_applicable": {},
        "blocked_tools": {},
    },
    "image_classifier_without_data": {
        "supported_tools": CORE_INFORMATION_TOOLS
        | {"get_prediction", "get_local_explanation", "explain_why_not"},
        "not_applicable": {
            "explain_how_to_be_that": "Image counterfactual generation has no image branch.",
            "explain_how_to_still_be_this": "Image stability analysis has no image branch.",
        },
        "blocked_tools": {
            "get_global_explanation": "The image global explainer requires training images.",
            "get_model_performance": "Image performance requires registered training images.",
        },
    },
    "image_classifier_with_data": {
        "supported_tools": CORE_INFORMATION_TOOLS
        | {
            "get_prediction",
            "get_global_explanation",
            "get_local_explanation",
            "explain_why_not",
            "get_model_performance",
        },
        "not_applicable": {
            "explain_how_to_be_that": "Image counterfactual generation has no image branch.",
            "explain_how_to_still_be_this": "Image stability analysis has no image branch.",
        },
        "blocked_tools": {},
    },
}

MODEL_PROFILES = {
    "text_model": {
        "modality": "tabular",
        "model_type": "classifier",
        "feature_names": (),
        "training_data_available": False,
        "input_kind": "unverified",
        "prediction_fact": None,
        "prediction_blocked_reason": (
            "Registry feature_specs are empty and no training-data schema is registered."
        ),
        "image_size": None,
        "color_mode": None,
        "tool_profile": "tabular_classifier_unverified_input",
    },
    "german_credit_classifier_2": {
        "modality": "tabular",
        "model_type": "classifier",
        "feature_names": (
            "checking_status",
            "duration",
            "credit_history",
            "purpose",
            "credit_amount",
            "savings_status",
            "employment",
            "installment_commitment",
            "personal_status",
            "other_parties",
            "residence_since",
            "property_magnitude",
            "age",
            "other_payment_plans",
            "housing",
            "existing_credits",
            "job",
            "num_dependents",
            "own_telephone",
            "foreign_worker",
        ),
        "training_data_available": True,
        "input_kind": "tabular",
        "prediction_fact": "payload.predicted_label",
        "prediction_blocked_reason": "",
        "image_size": None,
        "color_mode": None,
        "tool_profile": "tabular_classifier_with_data",
    },
    "sms_spam_text_classifier": {
        "modality": "text",
        "model_type": "classifier",
        "feature_names": ("text",),
        "training_data_available": True,
        "input_kind": "text",
        "prediction_fact": "payload.predicted_label",
        "prediction_blocked_reason": "",
        "image_size": None,
        "color_mode": None,
        "tool_profile": "text_classifier_with_data",
    },
    "bike_count_random_forest_xai": {
        "modality": "tabular",
        "model_type": "regressor",
        "feature_names": (
            "date",
            "temperature",
            "humidity",
            "windspeed",
            "wind_direction",
            "visibility",
            "precipitation",
            "sun",
            "windspeed_max",
            "precip_indic",
            "precip_type",
            "school_holiday_indicator",
            "public_holiday_indicator",
            "is_workday",
            "year",
            "month",
            "day",
            "dayofweek",
            "dayofyear",
            "weekofyear",
            "quarter",
            "is_weekend",
            "is_sunday",
            "is_monday",
            "is_friday",
            "sin_dayofyear",
            "cos_dayofyear",
            "sin_week",
            "cos_week",
            "sin_month",
            "cos_month",
            "is_summer",
            "is_winter",
            "is_spring",
            "is_autumn",
            "holiday_or_weekend",
            "good_bike_weather",
            "bad_weather",
            "cold",
            "warm",
            "hot",
            "temp_sun",
            "temp_humidity",
            "rain_workday",
            "sun_workday",
            "temp_workday",
            "mean_month",
            "mean_dayofweek",
            "mean_month_dayofweek",
            "mean_month_is_workday",
            "mean_month_is_weekend",
            "mean_weekofyear",
            "mean_dayofyear",
            "mean_good_bike_weather",
            "mean_bad_weather",
            "mean_month_good_bike_weather",
            "mean_dayofweek_good_bike_weather",
            "mean_month_is_workday_good_bike_weather",
        ),
        "training_data_available": True,
        "input_kind": "tabular",
        "prediction_fact": "payload.predicted_value",
        "prediction_blocked_reason": "",
        "image_size": None,
        "color_mode": None,
        "tool_profile": "tabular_regressor",
    },
    "insurance_charges_regressor": {
        "modality": "tabular",
        "model_type": "regressor",
        "feature_names": ("age", "sex", "bmi", "children", "smoker", "region"),
        "training_data_available": True,
        "input_kind": "tabular",
        "prediction_fact": "payload.predicted_value",
        "prediction_blocked_reason": "",
        "image_size": None,
        "color_mode": None,
        "tool_profile": "tabular_regressor",
    },
    "mnist_model_scripted": {
        "modality": "image",
        "model_type": "classifier",
        "feature_names": (),
        "training_data_available": False,
        "input_kind": "image_attachment",
        "prediction_fact": "payload.predicted_label",
        "prediction_blocked_reason": "",
        "image_size": (28, 28),
        "color_mode": "grayscale",
        "image_preprocessing": {
            "size": (28, 28),
            "color_mode": "grayscale",
            "normalize_mean": (0.1307,),
            "normalize_std": (0.3081,),
        },
        "tool_profile": "image_classifier_without_data",
    },
    "world_cup_score_predictor": {
        "modality": "tabular",
        "model_type": "classifier",
        "feature_names": (
            "home_team",
            "away_team",
            "tournament",
            "city",
            "country",
            "neutral",
            "year",
            "month",
        ),
        "training_data_available": True,
        "input_kind": "tabular",
        "prediction_fact": "payload.predicted_label",
        "prediction_blocked_reason": "",
        "image_size": None,
        "color_mode": None,
        "tool_profile": "tabular_classifier_with_data",
    },
    "heart-risk": {
        "modality": "tabular",
        "model_type": "classifier",
        "feature_names": ("age", "blood_pressure", "cholesterol", "smoker"),
        "training_data_available": True,
        "input_kind": "tabular",
        "prediction_fact": "payload.predicted_label",
        "prediction_blocked_reason": "",
        "image_size": None,
        "color_mode": None,
        "tool_profile": "tabular_classifier_with_data",
    },
    "sentiment": {
        "modality": "text",
        "model_type": "classifier",
        "feature_names": ("text",),
        "training_data_available": True,
        "input_kind": "text",
        "prediction_fact": "payload.predicted_label",
        "prediction_blocked_reason": "",
        "image_size": None,
        "color_mode": None,
        "tool_profile": "text_classifier_with_data",
    },
    "cifar10_eager_cnn": {
        "modality": "image",
        "model_type": "classifier",
        "feature_names": (),
        "training_data_available": False,
        "input_kind": "image_attachment",
        "prediction_fact": "payload.predicted_label",
        "prediction_blocked_reason": "",
        "image_size": (32, 32),
        "color_mode": "rgb",
        "image_preprocessing": {
            "size": (32, 32),
            "color_mode": "rgb",
            "resize_mode": "letterbox",
            "pad_value": 0.0,
            "normalize_mean": (),
            "normalize_std": (),
        },
        "tool_profile": "image_classifier_without_data",
    },
    "mnist_kaggle_eager_cnn": {
        "modality": "image",
        "model_type": "classifier",
        "feature_names": (),
        "training_data_available": True,
        "input_kind": "image_attachment",
        "prediction_fact": "payload.predicted_label",
        "prediction_blocked_reason": "",
        "image_size": (28, 28),
        "color_mode": "grayscale",
        "image_preprocessing": {
            "size": (28, 28),
            "color_mode": "grayscale",
            "resize_mode": "letterbox",
            "pad_value": 0.0,
            "normalize_mean": (0.1307,),
            "normalize_std": (0.3081,),
        },
        "tool_profile": "image_classifier_with_data",
    },
    "diabetes_model": {
        "modality": "tabular",
        "model_type": "classifier",
        "feature_names": (
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigree",
            "Age",
        ),
        "training_data_available": True,
        "input_kind": "tabular",
        "prediction_fact": "payload.predicted_label",
        "prediction_blocked_reason": "",
        "image_size": None,
        "color_mode": None,
        "tool_profile": "tabular_classifier_with_data",
    },
}

EXPECTED_IMAGE_PREPROCESSING = {
    "mnist_model_scripted": {
        "size": (28, 28),
        "color_mode": "grayscale",
        "normalize_mean": (0.1307,),
        "normalize_std": (0.3081,),
    },
    "cifar10_eager_cnn": {
        "size": (32, 32),
        "color_mode": "rgb",
        "resize_mode": "letterbox",
        "pad_value": 0.0,
        "normalize_mean": (),
        "normalize_std": (),
    },
    "mnist_kaggle_eager_cnn": {
        "size": (28, 28),
        "color_mode": "grayscale",
        "resize_mode": "letterbox",
        "pad_value": 0.0,
        "normalize_mean": (0.1307,),
        "normalize_std": (0.3081,),
    },
}

EXPECTED_MODEL_PROFILE_FACTS = {
    "text_model": ("tabular", "classifier", 0, False, "unverified", None),
    "german_credit_classifier_2": (
        "tabular",
        "classifier",
        20,
        True,
        "tabular",
        "payload.predicted_label",
    ),
    "sms_spam_text_classifier": ("text", "classifier", 1, True, "text", "payload.predicted_label"),
    "bike_count_random_forest_xai": (
        "tabular",
        "regressor",
        58,
        True,
        "tabular",
        "payload.predicted_value",
    ),
    "insurance_charges_regressor": (
        "tabular",
        "regressor",
        6,
        True,
        "tabular",
        "payload.predicted_value",
    ),
    "mnist_model_scripted": (
        "image",
        "classifier",
        0,
        False,
        "image_attachment",
        "payload.predicted_label",
    ),
    "world_cup_score_predictor": (
        "tabular",
        "classifier",
        8,
        True,
        "tabular",
        "payload.predicted_label",
    ),
    "heart-risk": ("tabular", "classifier", 4, True, "tabular", "payload.predicted_label"),
    "sentiment": ("text", "classifier", 1, True, "text", "payload.predicted_label"),
    "cifar10_eager_cnn": (
        "image",
        "classifier",
        0,
        False,
        "image_attachment",
        "payload.predicted_label",
    ),
    "mnist_kaggle_eager_cnn": (
        "image",
        "classifier",
        0,
        True,
        "image_attachment",
        "payload.predicted_label",
    ),
    "diabetes_model": ("tabular", "classifier", 8, True, "tabular", "payload.predicted_label"),
}


def test_model_compatibility_profiles_capture_catalog_contracts() -> None:
    profiles = globals().get("MODEL_PROFILES", {})
    assert set(profiles) == REGISTERED_MODELS, (
        f"model profile inventory mismatch: missing={sorted(REGISTERED_MODELS - set(profiles))}, "
        f"unexpected={sorted(set(profiles) - REGISTERED_MODELS)}"
    )

    required_information_tools = {
        "get_model_information",
        "get_data_information",
        "get_output_information",
    }
    supported_across_profiles = set().union(
        *(contract["supported_tools"] for contract in PROFILE_TOOL_CONTRACTS.values())
    )
    assert supported_across_profiles == set(ALL_XAI_TOOLS)

    for model_name, expected in EXPECTED_MODEL_PROFILE_FACTS.items():
        profile = profiles[model_name]
        actual = (
            profile["modality"],
            profile["model_type"],
            len(profile["feature_names"]),
            profile["training_data_available"],
            profile["input_kind"],
            profile["prediction_fact"],
        )
        assert actual == expected, f"incorrect profile for {model_name}: {actual} != {expected}"
        tool_contract = PROFILE_TOOL_CONTRACTS[profile["tool_profile"]]
        supported_tools = tool_contract["supported_tools"]
        not_applicable = tool_contract["not_applicable"]
        blocked_tools = tool_contract["blocked_tools"]
        assert required_information_tools <= supported_tools
        assert supported_tools | set(not_applicable) | set(blocked_tools) == set(ALL_XAI_TOOLS)
        assert supported_tools.isdisjoint(not_applicable)
        assert supported_tools.isdisjoint(blocked_tools)
        assert set(not_applicable).isdisjoint(blocked_tools)
        assert all(reason.strip() for reason in not_applicable.values())
        assert all(reason.strip() for reason in blocked_tools.values())
        if profile["prediction_fact"] is None:
            assert profile["prediction_blocked_reason"].strip()
            assert "get_prediction" in blocked_tools
        else:
            assert "get_prediction" in supported_tools
        if profile["modality"] == "image":
            assert profile["image_size"] in {(28, 28), (32, 32)}
            assert profile["color_mode"] in {"grayscale", "rgb"}
            assert profile.get("image_preprocessing") == EXPECTED_IMAGE_PREPROCESSING[model_name]
        else:
            assert profile["image_size"] is None
            assert profile["color_mode"] is None
            assert profile.get("image_preprocessing") is None
