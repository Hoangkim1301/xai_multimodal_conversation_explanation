"""Tests for src.xai.image — Grad-CAM and LIME for image classifiers."""

import base64

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.xai.image import ImageExplainer
import src.xai.image as image_module


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class TinyCNN(nn.Module):
    """Minimal CNN for 32x32 RGB images, 2 output classes."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, padding=1)
        self.fc = nn.Linear(8 * 8 * 8, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        return self.fc(x)


@pytest.fixture
def tiny_cnn():
    """Train a tiny CNN for ~30 epochs on random data."""
    model = TinyCNN()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    X = torch.randn(20, 3, 32, 32)
    y = torch.randint(0, 2, (20,))
    for _ in range(30):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        optimizer.step()
    model.eval()
    return model


@pytest.fixture
def sample_image_tensor():
    """Random 4D tensor (1, 3, 32, 32) in [0, 1] float32."""
    return torch.rand(1, 3, 32, 32, dtype=torch.float32)


@pytest.fixture
def preprocessed_tensor():
    """Standard normal 4D tensor (1, 3, 32, 32)."""
    return torch.randn(1, 3, 32, 32, dtype=torch.float32)


@pytest.fixture
def explainer():
    return ImageExplainer()


# ---------------------------------------------------------------------------
# Grad-CAM explain
# ---------------------------------------------------------------------------


class TestGradCAMExplain:

    def test_explain_gradcam_returns_expected_keys(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"

        for key in ("method", "predicted_label", "heatmap_b64",
                     "overlay_b64", "top_regions",
                     "predicted_class_index", "target_class_index"):
            assert key in result, f"Missing key: {key}"

        assert result["method"] == "gradcam"


    def test_explain_gradcam_predicted_class_is_valid(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["predicted_class_index"] in (0, 1)
        assert result["target_class_index"] in (0, 1)

    def test_explain_gradcam_target_class_overrides(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, target_class=0, method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["target_class_index"] == 0

    def test_explain_gradcam_target_class_out_of_range_fallback(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, target_class=99, method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["target_class_index"] in (0, 1)

    def test_explain_auto_routes_to_gradcam(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="auto"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["method"] == "gradcam"

    def test_explain_gradcam_invalid_layer_returns_error(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor,
            layer_name="nonexistent_layer", method="gradcam"
        )
        assert "error" in result

    def test_explain_gradcam_correct_layer_name(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor,
            layer_name="conv2", method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["method"] == "gradcam"

    def test_explain_gradcam_heatmap_b64_is_valid_png(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        raw = base64.b64decode(result["heatmap_b64"])
        assert raw[:1] == b"\x89"

    def test_explain_gradcam_overlay_b64_is_valid_png(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        raw = base64.b64decode(result["overlay_b64"])
        assert raw[:1] == b"\x89"

    def test_explain_gradcam_top_regions_is_list_of_dicts(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        regions = result["top_regions"]
        assert isinstance(regions, list)
        if len(regions) > 0:
            region = regions[0]
            assert "centroid_y" in region
            assert "centroid_x" in region
            assert "area" in region
            assert "mean_intensity" in region

    def test_explain_gradcam_top_regions_sorted_by_intensity(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        regions = result["top_regions"]
        if len(regions) > 1:
            intensities = [r["mean_intensity"] for r in regions]
            assert intensities == sorted(intensities, reverse=True)

    def test_explain_gradcam_predicted_label_format(self,
                                                     tiny_cnn,
                                                     sample_image_tensor,
                                                     explainer):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="gradcam"
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert isinstance(result["predicted_label"], str)
        assert result["predicted_label"].startswith("class_")


# ---------------------------------------------------------------------------
# Occlusion sensitivity (TorchScript-compatible Grad-CAM fallback)
# ---------------------------------------------------------------------------

class TestOcclusionExplain:

    def test_auto_uses_occlusion_for_torchscript_cnn(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        scripted_model = torch.jit.trace(tiny_cnn, sample_image_tensor)

        result = explainer.explain(scripted_model, sample_image_tensor, method="auto")

        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["method"] == "occlusion"
        assert result["target_class_index"] == result["predicted_class_index"]
        assert result["patch_size"] == 4
        assert result["stride"] == 2
        assert base64.b64decode(result["heatmap_b64"])[:1] == b"\x89"


# ---------------------------------------------------------------------------
# LIME explain
# ---------------------------------------------------------------------------

class TestLIMEExplain:

    def _lime_available(self):
        try:
            import lime  # noqa: F401
            import skimage  # noqa: F401
            return True
        except ImportError:
            return False

    @pytest.mark.skipif(
        not locals().get("_lime_available", lambda: True),
        reason="lime or skimage not installed"
    )
    def test_explain_lime_returns_expected_keys(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        try:
            import lime  # noqa: F401
            import skimage  # noqa: F401
        except ImportError:
            pytest.skip("lime or skimage not installed")

        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="lime", n_segments=10
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"

        for key in ("method", "predicted_label", "heatmap_b64",
                     "overlay_b64", "top_regions", "n_segments"):
            assert key in result, f"Missing key: {key}"

        assert result["method"] == "lime"

    def test_explain_lime_heatmap_b64_valid_png(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        try:
            import lime  # noqa: F401
            import skimage  # noqa: F401
        except ImportError:
            pytest.skip("lime or skimage not installed")

        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="lime", n_segments=10
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        raw = base64.b64decode(result["heatmap_b64"])
        assert raw[:1] == b"\x89"

    def test_explain_lime_predicted_label(self,
                                           tiny_cnn,
                                           sample_image_tensor,
                                           explainer):
        try:
            import lime  # noqa: F401
            import skimage  # noqa: F401
        except ImportError:
            pytest.skip("lime or skimage not installed")

        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="lime", n_segments=10
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert isinstance(result["predicted_label"], str)
        assert result["predicted_label"].startswith("class_")

    def test_explain_lime_top_regions(self,
                                       tiny_cnn,
                                       sample_image_tensor,
                                       explainer):
        try:
            import lime  # noqa: F401
            import skimage  # noqa: F401
        except ImportError:
            pytest.skip("lime or skimage not installed")

        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="lime", n_segments=10
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert isinstance(result["top_regions"], list)

    def test_explain_lime_with_target_class(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        try:
            import lime  # noqa: F401
            import skimage  # noqa: F401
        except ImportError:
            pytest.skip("lime or skimage not installed")

        result = explainer.explain(
            tiny_cnn, sample_image_tensor,
            method="lime", n_segments=10, target_class=1
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["predicted_class_index"] == 1


# ---------------------------------------------------------------------------
# Global explain
# ---------------------------------------------------------------------------


class TestGlobalExplain:

    def test_global_explain_returns_expected_keys(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        training_data = [sample_image_tensor for _ in range(5)]
        result = explainer.global_explain(tiny_cnn, training_data, n_samples=3)
        assert "error" not in result, f"Unexpected error: {result.get('error')}"

        for key in ("method", "average_heatmap_b64", "overlay_b64", "sample_count"):
            assert key in result, f"Missing key: {key}"

        assert result["method"] == "gradcam_global"
        assert result["sample_count"] == 3

    def test_global_explain_no_data_returns_error(self, tiny_cnn, explainer):
        result = explainer.global_explain(tiny_cnn, None)
        assert "error" in result
        assert "Training data not available" in result["error"]

    def test_global_explain_average_heatmap_b64_valid(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        training_data = [sample_image_tensor for _ in range(3)]
        result = explainer.global_explain(tiny_cnn, training_data)
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        raw = base64.b64decode(result["average_heatmap_b64"])
        assert raw[:1] == b"\x89"

    def test_global_explain_limited_by_n_samples(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        training_data = [sample_image_tensor for _ in range(10)]
        result = explainer.global_explain(
            tiny_cnn, training_data, n_samples=3
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["sample_count"] == 3

    def test_global_explain_uses_occlusion_for_torchscript_model(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        scripted = torch.jit.script(tiny_cnn)

        result = explainer.global_explain(
            scripted, [sample_image_tensor], n_samples=1
        )

        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["method"] == "occlusion_global"
        assert result["sample_count"] == 1
        assert "average_heatmap_b64" in result


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:

    def test_explain_invalid_input_returns_error(
        self, tiny_cnn, explainer
    ):
        result = explainer.explain(
            tiny_cnn, "not_an_image", method="gradcam"
        )
        assert "error" in result

    def test_explain_none_input_returns_error(
        self, tiny_cnn, explainer
    ):
        result = explainer.explain(
            tiny_cnn, None, method="gradcam"
        )
        assert "error" in result

    def test_explain_unsupported_method_returns_error(
        self, tiny_cnn, sample_image_tensor, explainer
    ):
        result = explainer.explain(
            tiny_cnn, sample_image_tensor, method="invalid_method"
        )
        assert "error" in result

    def test_explain_exception_wrapped_in_error(
        self, explainer
    ):
        broken_model = object()
        result = explainer.explain(
            broken_model, "bad", method="gradcam"
        )
        assert "error" in result


# ---------------------------------------------------------------------------
# Utility: _ensure_tensor
# ---------------------------------------------------------------------------


class TestEnsureTensor:

    def test_numpy_3d_to_4d_tensor(self, explainer):
        arr = np.random.rand(3, 32, 32).astype(np.float32)
        result = explainer._ensure_tensor(arr)
        assert result is not None
        assert isinstance(result, torch.Tensor)
        assert result.shape == (1, 3, 32, 32)

    def test_numpy_4d_stays_4d(self, explainer):
        arr = np.random.rand(1, 3, 32, 32).astype(np.float32)
        result = explainer._ensure_tensor(arr)
        assert result is not None
        assert result.shape == (1, 3, 32, 32)

    def test_tensor_4d_passthrough(self, sample_image_tensor, explainer):
        result = explainer._ensure_tensor(sample_image_tensor)
        assert result is not None
        assert result.shape == (1, 3, 32, 32)

    def test_tensor_3d_unsqueezed(self, explainer):
        tensor = torch.rand(3, 32, 32, dtype=torch.float32)
        result = explainer._ensure_tensor(tensor)
        assert result is not None
        assert result.shape == (1, 3, 32, 32)

    def test_garbage_returns_none(self, explainer):
        assert explainer._ensure_tensor("hello") is None
        assert explainer._ensure_tensor(None) is None
        assert explainer._ensure_tensor(42) is None

    def test_2d_tensor_returns_none(self, explainer):
        tensor = torch.rand(32, 32, dtype=torch.float32)
        assert explainer._ensure_tensor(tensor) is None


# ---------------------------------------------------------------------------
# Utility: _normalize_heatmap
# ---------------------------------------------------------------------------


class TestNormalizeHeatmap:

    def test_all_zeros_returns_zeros(self, explainer):
        hm = np.zeros((4, 4), dtype=np.float32)
        result = explainer._normalize_heatmap(hm)
        assert np.allclose(result, 0.0)

    def test_range_normalized_to_0_1(self, explainer):
        hm = np.arange(16, dtype=np.float32).reshape(4, 4) + 5
        result = explainer._normalize_heatmap(hm)
        assert np.isclose(result.min(), 0.0)
        assert np.isclose(result.max(), 1.0)

    def test_negative_values_normalized(self, explainer):
        hm = np.array([[-1, 0, 1]], dtype=np.float32)
        result = explainer._normalize_heatmap(hm)
        assert np.isclose(result.min(), 0.0)
        assert np.isclose(result.max(), 1.0)

    def test_returns_float32(self, explainer):
        hm = np.ones((4, 4), dtype=np.float64)
        result = explainer._normalize_heatmap(hm)
        assert result.dtype == np.float32

    def test_constant_heatmap_returns_zeros(self, explainer):
        hm = np.ones((4, 4), dtype=np.float32) * 7.0
        result = explainer._normalize_heatmap(hm)
        assert np.allclose(result, 0.0)


# ---------------------------------------------------------------------------
# Utility: _extract_top_regions
# ---------------------------------------------------------------------------


class TestExtractTopRegions:

    def test_returns_sorted_regions(self, explainer):
        hm = np.zeros((10, 10), dtype=np.float32)
        hm[0:2, 0:2] = 1.0
        hm[8:10, 8:10] = 0.3
        regions = explainer._extract_top_regions(hm, n=5)
        assert isinstance(regions, list)
        if len(regions) > 1:
            intensities = [r["mean_intensity"] for r in regions]
            assert intensities == sorted(intensities, reverse=True)

    def test_zeros_heatmap_returns_region_with_zero_intensity(self,
                                                               explainer):
        hm = np.zeros((2, 2), dtype=np.float32)
        regions = explainer._extract_top_regions(hm, n=5)
        assert isinstance(regions, list)
        assert len(regions) >= 1
        assert regions[0]["mean_intensity"] == 0.0

    def test_region_has_required_keys(self, explainer):
        hm = np.zeros((10, 10), dtype=np.float32)
        hm[4:6, 4:6] = 1.0
        regions = explainer._extract_top_regions(hm)
        if regions:
            keys = {"centroid_y", "centroid_x", "area", "mean_intensity"}
            assert keys.issubset(set(regions[0].keys()))

    def test_respects_n_limit(self, explainer):
        hm = np.ones((10, 10), dtype=np.float32)
        hm[0:2, 0:2] = 0.0
        hm[3:5, 3:5] = 0.0
        hm[7:9, 7:9] = 0.0
        regions = explainer._extract_top_regions(hm, n=2)
        assert len(regions) <= 2

    def test_intensities_between_0_and_1(self, explainer):
        hm = np.random.rand(10, 10).astype(np.float32)
        regions = explainer._extract_top_regions(hm)
        for r in regions:
            assert 0.0 <= r["mean_intensity"] <= 1.1


# ---------------------------------------------------------------------------
# Utility: _format_label
# ---------------------------------------------------------------------------


class TestFormatLabel:

    def test_model_with_classes_attribute(self, tiny_cnn, explainer):
        tiny_cnn.classes_ = ["cat", "dog"]
        assert explainer._format_label(tiny_cnn, 0) == "cat"
        assert explainer._format_label(tiny_cnn, 1) == "dog"

    def test_model_without_classes_attribute(self, tiny_cnn, explainer):
        if hasattr(tiny_cnn, "classes_"):
            del tiny_cnn.classes_
        assert explainer._format_label(tiny_cnn, 0) == "class_0"
        assert explainer._format_label(tiny_cnn, 5) == "class_5"

    def test_oob_class_index_falls_back(self, tiny_cnn, explainer):
        tiny_cnn.classes_ = ["cat", "dog"]
        label = explainer._format_label(tiny_cnn, 99)
        assert label == "class_99"


# ---------------------------------------------------------------------------
# Utility: shared payload contract
# ---------------------------------------------------------------------------


class TestBuildVisualResult:

    def test_uses_model_classes_and_common_schema(self, explainer):
        class NamedModel:
            classes_ = ["cat", "dog"]

        heatmap = np.array([[0.0, 1.0], [0.2, 0.9]], dtype=np.float32)
        result = explainer._build_visual_result(
            method="gradcam",
            model=NamedModel(),
            heatmap=heatmap,
            predicted_class_index=1,
            target_class_index=0,
        )

        assert result["method"] == "gradcam"
        assert result["predicted_label"] == "dog"
        assert result["predicted_class_index"] == 1
        assert result["target_class_index"] == 0
        assert isinstance(result["top_regions"], list)
        assert base64.b64decode(result["heatmap_b64"])[:1] == b"\x89"


class TestHeatmapProjection:

    def test_project_heatmap_removes_padding_and_restores_original_size(self):
        heatmap = np.ones((32, 32), dtype=np.float32)
        heatmap[:8, :] = 0.0
        heatmap[24:, :] = 0.0

        projected = image_module.project_heatmap_to_original(
            heatmap,
            {
                "original_size": {"width": 80, "height": 40},
                "model_input_size": {"width": 32, "height": 32},
                "resized_content_size": {"width": 32, "height": 16},
                "padding": {"left": 0, "top": 8, "right": 0, "bottom": 8},
            },
        )

        assert projected.shape == (40, 80)
        assert np.allclose(projected, 1.0)

    def test_project_low_resolution_heatmap_before_removing_padding(self):
        heatmap = np.ones((8, 8), dtype=np.float32)

        projected = image_module.project_heatmap_to_original(
            heatmap,
            {
                "original_size": {"width": 80, "height": 40},
                "model_input_size": {"width": 32, "height": 32},
                "resized_content_size": {"width": 32, "height": 16},
                "padding": {"left": 0, "top": 8, "right": 0, "bottom": 8},
            },
        )

        assert projected.shape == (40, 80)
        assert np.allclose(projected, 1.0)

    def test_explanation_includes_original_space_overlay(self, tiny_cnn, explainer):
        result = explainer.explain(
            tiny_cnn,
            torch.zeros((1, 3, 32, 32)),
            method="occlusion",
            original_image=np.zeros((40, 80, 3), dtype=np.uint8),
            transform_info={
                "original_size": {"width": 80, "height": 40},
                "model_input_size": {"width": 32, "height": 32},
                "resized_content_size": {"width": 32, "height": 16},
                "padding": {"left": 0, "top": 8, "right": 0, "bottom": 8},
            },
        )

        assert "error" not in result
        assert result["visualization_space"] == "original"
        assert result["original_overlay_b64"]

    def test_gradcam_low_resolution_heatmap_includes_original_overlay(
        self, tiny_cnn, explainer
    ):
        result = explainer._build_visual_result(
            method="gradcam",
            model=tiny_cnn,
            heatmap=np.ones((8, 8), dtype=np.float32),
            predicted_class_index=1,
            original_image=np.zeros((40, 80, 3), dtype=np.uint8),
            transform_info={
                "original_size": {"width": 80, "height": 40},
                "model_input_size": {"width": 32, "height": 32},
                "resized_content_size": {"width": 32, "height": 16},
                "padding": {"left": 0, "top": 8, "right": 0, "bottom": 8},
            },
        )

        assert result["visualization_space"] == "original"
        assert result["original_overlay_b64"]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:

    def test_explain_with_numpy_array_input(
        self, tiny_cnn, explainer
    ):
        arr = np.random.rand(3, 32, 32).astype(np.float32)
        result = explainer.explain(tiny_cnn, arr, method="gradcam")
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["method"] == "gradcam"

    def test_explain_with_numpy_4d_input(
        self, tiny_cnn, explainer
    ):
        arr = np.random.rand(1, 3, 32, 32).astype(np.float32)
        result = explainer.explain(tiny_cnn, arr, method="gradcam")
        assert "error" not in result, f"Unexpected error: {result.get('error')}"

    def test_global_explain_invalid_samples_returns_error(
        self, tiny_cnn, explainer
    ):
        result = explainer.global_explain(tiny_cnn, ["not_tensors", 42])
        assert "error" in result

    def test_lime_with_numpy_input(self, tiny_cnn, explainer):
        try:
            import lime  # noqa: F401
            import skimage  # noqa: F401
        except ImportError:
            pytest.skip("lime or skimage not installed")

        arr = np.random.rand(1, 3, 32, 32).astype(np.float32)
        result = explainer.explain(
            tiny_cnn, arr, method="lime", n_segments=10
        )
        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["method"] == "lime"

    def test_heatmap_to_b64_small_heatmap(self, explainer):
        hm = np.random.rand(4, 4).astype(np.float32)
        b64 = explainer._heatmap_to_base64(hm)
        assert isinstance(b64, str)
        assert len(b64) > 10

    def test_overlay_to_b64_same_as_heatmap(self, explainer):
        hm = np.random.rand(4, 4).astype(np.float32)
        h = explainer._heatmap_to_base64(hm)
        o = explainer._overlay_to_base64(hm)
        assert h == o
