from src.config.prompts import render_model_catalog


def test_render_model_catalog_includes_image_input_contract():
    prompt = render_model_catalog(
        [
            {
                "model_id": "image-model",
                "name": "CIFAR image model",
                "modality": "image",
                "model_type": "classifier",
                "framework": "torch",
                "dataset_name": "CIFAR-10",
                "classes": ["cat", "dog"],
                "feature_summary": "No structured feature metadata provided.",
                "routing_hints": ["image input"],
                "image_preprocessing": {
                    "size": [32, 32],
                    "color_mode": "rgb",
                    "resize_mode": "letterbox",
                },
            }
        ]
    )

    assert "input_size=32x32" in prompt
    assert "color_mode=rgb" in prompt
    assert "resize=letterbox" in prompt


def test_render_model_catalog_marks_unknown_image_contract():
    prompt = render_model_catalog(
        [
            {
                "model_id": "unconfigured-image-model",
                "name": "Unconfigured image model",
                "modality": "image",
                "model_type": "classifier",
                "framework": "torch",
                "dataset_name": "Custom images",
                "classes": ["cat", "dog"],
                "feature_summary": "No structured feature metadata provided.",
                "routing_hints": ["image input"],
            }
        ]
    )

    assert "image_preprocessing=unspecified" in prompt
    assert "do not guess" in prompt


def test_prompt_and_tool_description_agree_on_single_model_omission():
    from src.agent.tools.registry import discover_tools
    from src.config.prompts import SYSTEM_PROMPT, build_system_prompt

    entry = {"model_id": "m1", "name": "M1", "modality": "tabular"}
    prompt = build_system_prompt([entry])

    assert "more than one model is registered or the user names a model" in SYSTEM_PROMPT
    assert "With a single registered model it may be omitted" in SYSTEM_PROMPT
    assert "it may be omitted with a single model" in prompt
    for tool in discover_tools(disabled=()):
        description = tool.args["model_id"]["description"]
        assert "omit when only one model exists" in description, tool.name
