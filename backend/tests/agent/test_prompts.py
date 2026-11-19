from src.config.prompts import SYSTEM_PROMPT, build_system_prompt, render_model_catalog


def test_system_prompt_forbids_cannot_see_answers_for_explicit_image_xai():
    prompt = build_system_prompt([])

    assert "never need to see or describe an image to run image XAI" in prompt
    assert "ALWAYS call the relevant image tool" in prompt
    assert "Never say you cannot see or do not have the image" in prompt
    assert "never ask the user to re-upload or describe it" in prompt
    assert "Relay that reason and ask the user to attach an image" in prompt
    assert "This works even when you cannot visually inspect the attachment" not in SYSTEM_PROMPT


def test_system_prompt_keeps_supporting_attachment_as_context_only():
    prompt = build_system_prompt([])

    assert "is only conversational context" in prompt
    assert "Do not select an image XAI model because an attachment exists" in prompt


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


def test_render_model_catalog_lists_every_tabular_feature_name():
    names = [f"feature_{i}" for i in range(8)]
    entry = {
        "model_id": "tab",
        "name": "Tabular model",
        "modality": "tabular",
        "model_type": "classifier",
        "framework": "sklearn",
        "classes": ["0", "1"],
        "feature_names": names,
        "feature_summary": "8 features. Preview: feature_0, feature_1...",
        "routing_hints": [],
    }

    prompt = render_model_catalog([entry])

    assert f"input_feature_names=[{', '.join(names)}]" in prompt
    text_prompt = render_model_catalog([{**entry, "modality": "text"}])
    assert "input_feature_names" not in text_prompt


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
