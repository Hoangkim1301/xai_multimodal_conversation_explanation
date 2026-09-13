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
