from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_fixtures import build_fixtures


def test_fixture_builder_is_reproducible(tmp_path: Path) -> None:
    first = build_fixtures(tmp_path / "first", seed=20260731)
    second = build_fixtures(tmp_path / "second", seed=20260731)

    assert first.logical_manifest() == second.logical_manifest()
    assert first.tabular_training_sha256 == second.tabular_training_sha256
    assert first.text_training_sha256 == second.text_training_sha256
    assert first.bright_image_sha256 == second.bright_image_sha256
    assert first.dark_image_sha256 == second.dark_image_sha256


def test_fixture_builder_creates_expected_public_assets(tmp_path: Path) -> None:
    manifest = build_fixtures(tmp_path, seed=20260731)

    expected = {
        "heart-risk.pkl",
        "heart-risk-training.csv",
        "heart-risk-metadata.json",
        "sentiment.pkl",
        "sentiment-training.csv",
        "sentiment-metadata.json",
        "tiny-image.pkl",
        "tiny-image-metadata.json",
        "bright-square.png",
        "dark-square.png",
        "manifest.json",
    }
    assert expected == {path.name for path in tmp_path.iterdir()}
    assert manifest.seed == 20260731
    assert set(manifest.predictions) == {"tabular", "text", "image"}
