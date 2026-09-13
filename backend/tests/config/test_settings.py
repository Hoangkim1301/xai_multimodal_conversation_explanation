from src.config.settings import Settings


def test_settings_ignores_unrelated_dotenv_variables(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=openai-compatible\n"
        "IMAGE_NAMESPACE=simxai\n"
        "FRONTEND_PORT=5173\n",
        encoding="utf-8",
    )

    loaded = Settings(_env_file=env_file)

    assert loaded.llm_provider == "openai-compatible"
    assert "IMAGE_NAMESPACE" not in loaded.model_dump()


def test_settings_has_decoded_image_pixel_limit():
    loaded = Settings()

    assert loaded.max_image_pixels == 16_777_216
