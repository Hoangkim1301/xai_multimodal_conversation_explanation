"""Unit tests for Integrated Gradients (Sundararajan et al., ICML 2017)."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.xai.image import ImageExplainer
from src.xai.integrated_gradients import (
    IntegratedGradients4Image,
    format_ig_display_heatmap,
)


class _ToyLinearClassifier(nn.Module):
    def __init__(self, weights: torch.Tensor):
        super().__init__()
        self.register_buffer("w", weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = (x * self.w).sum(dim=(1, 2, 3))
        return torch.stack([score, -score], dim=1)


class _NonlinearCNN(nn.Module):
    """Differentiable CNN compatible with eager PyTorch and TorchScript."""

    def __init__(self):
        super().__init__()
        self.classes_ = ["background", "top_left"]
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.fc = nn.Linear(4 * 8 * 8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv(x))
        h = F.avg_pool2d(h, 2)
        return self.fc(h.flatten(1))


class _QuadrantInteractionModel(nn.Module):
    """f(x) = mean(top-left) * mean(bottom-right) for symmetry & dummy tests."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tl = x[:, :, :4, :4].mean(dim=(1, 2, 3))
        br = x[:, :, 4:, 4:].mean(dim=(1, 2, 3))
        score = tl * br
        return torch.stack([-score, score], dim=1)


def test_ig_completeness_and_exact_linear_weights_across_quadratures():
    weights = torch.linspace(0.1, 2.0, 64).reshape(1, 1, 8, 8)
    weights = weights / weights.sum()
    model = _ToyLinearClassifier(weights)
    x = torch.ones((1, 1, 8, 8), dtype=torch.float32) * 2.0

    for quad in ("gauss_legendre", "riemann_midpoint", "riemann_trapezoid"):
        ig = IntegratedGradients4Image(n_steps=20, baseline="zero", quadrature=quad)
        res = ig.explain(model, x, target_class=0, return_details=True)
        assert res.convergence_delta < 1e-5, f"{quad}: delta={res.convergence_delta}"
        assert torch.allclose(res.spatial_attribution, weights[0] * 2.0, atol=1e-5)


def test_ig_nonlinear_completeness_dummy_and_symmetry_axioms():
    # 1. Nonlinear interaction model: f(x) = mean(TL) * mean(BR)
    inter_model = _QuadrantInteractionModel()
    x = torch.ones((1, 1, 8, 8), dtype=torch.float32)
    ig = IntegratedGradients4Image(n_steps=32, baseline="zero", quadrature="gauss_legendre")
    res = ig.explain(inter_model, x, target_class=1, return_details=True)

    assert res.convergence_delta < 1e-5
    tl_sum = float(res.spatial_attribution[0, :4, :4].sum().item())
    br_sum = float(res.spatial_attribution[0, 4:, 4:].sum().item())
    dummy_sum = float(
        res.spatial_attribution[0, :4, 4:].abs().sum().item()
        + res.spatial_attribution[0, 4:, :4].abs().sum().item()
    )
    assert abs(tl_sum - 0.5) < 1e-4
    assert abs(br_sum - 0.5) < 1e-4
    assert dummy_sum < 1e-6

    # 2. Smooth nonlinear CNN with blur baseline
    torch.manual_seed(7)
    cnn = _NonlinearCNN().eval()
    img = torch.randn((1, 3, 16, 16), dtype=torch.float32)
    ig_cnn = IntegratedGradients4Image(n_steps=50, baseline="blur", quadrature="gauss_legendre")
    cnn_res = ig_cnn.explain(cnn, img, return_details=True)
    assert cnn_res.relative_delta < 1e-3, f"Relative delta too high: {cnn_res.relative_delta}"


def test_ig_works_on_torchscript_traced_and_scripted_models():
    torch.manual_seed(11)
    cnn = _NonlinearCNN().eval()
    img = torch.randn((1, 3, 16, 16), dtype=torch.float32)
    traced = torch.jit.trace(cnn, img)
    scripted = torch.jit.script(cnn)

    ig = IntegratedGradients4Image(n_steps=30, baseline="blur")
    eager_res = ig.explain(cnn, img, target_class=1, return_details=True)
    traced_res = ig.explain(traced, img, target_class=1, return_details=True)
    scripted_res = ig.explain(scripted, img, target_class=1, return_details=True)

    assert torch.allclose(eager_res.spatial_attribution, traced_res.spatial_attribution, atol=1e-4)
    assert torch.allclose(
        eager_res.spatial_attribution, scripted_res.spatial_attribution, atol=1e-4
    )
    assert traced_res.relative_delta < 1e-3


def test_ig_baselines_score_modes_smoothgrad_and_nondiff_error():
    torch.manual_seed(3)
    cnn = _NonlinearCNN().eval()
    img = torch.randn((1, 3, 16, 16), dtype=torch.float32)

    for baseline in ("blur", "zero", "black", "mean", "random", 0.0, (0.1, 0.2, 0.3)):
        ig = IntegratedGradients4Image(n_steps=16, baseline=baseline, seed=42)
        attr = ig.explain(cnn, img, target_class=1)
        assert attr.shape == (1, 16, 16)
        assert torch.isfinite(attr).all()

    # Probability & contrastive modes
    ig_prob = IntegratedGradients4Image(n_steps=32, baseline="zero")
    res_prob = ig_prob.explain(cnn, img, target_class=1, score_mode="prob", return_details=True)
    assert res_prob.relative_delta < 1e-2

    res_contrast = ig_prob.explain(
        cnn,
        img,
        target_class=1,
        contrast_class=0,
        score_mode="contrast_source_minus_target",
        return_details=True,
    )
    assert res_contrast.relative_delta < 1e-3

    # SmoothGrad-IG
    sg = IntegratedGradients4Image(
        n_steps=12, baseline="blur", n_noise_samples=3, noise_std=0.05, seed=9
    )
    sg_attr = sg.explain(cnn, img, target_class=1)
    assert sg_attr.shape == (1, 16, 16)
    assert torch.isfinite(sg_attr).all()

    # Non-differentiable black-box model must fail clearly
    def nondiff_model(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return cnn(x)

    with pytest.raises(RuntimeError):
        ig_prob.explain(nondiff_model, img, target_class=1)


def test_image_explainer_integrated_gradients_routing_and_aliases():
    torch.manual_seed(5)
    cnn = _NonlinearCNN().eval()
    scripted = torch.jit.script(cnn)
    img = torch.randn((1, 3, 16, 16), dtype=torch.float32)
    orig = np.zeros((24, 32, 3), dtype=np.uint8)
    transform_info = {
        "original_size": {"width": 32, "height": 24},
        "model_input_size": {"width": 16, "height": 16},
        "resized_content_size": {"width": 16, "height": 12},
        "padding": {"left": 0, "top": 2, "right": 0, "bottom": 2},
    }

    explainer = ImageExplainer()

    # Default "auto" still routes to GEFA
    res_auto = explainer.explain(cnn, img, method="auto", sample_num=16)
    assert res_auto["method"] == "gefa"

    # Explicit "integrated_gradients" and alias "ig" work on TorchScript + original projection
    for method_name in ("integrated_gradients", "ig", "Integrated Gradients"):
        res = explainer.explain(
            scripted,
            img,
            method=method_name,
            n_steps=20,
            original_image=orig,
            transform_info=transform_info,
        )
        assert "error" not in res, res
        assert res["method"] == "integrated_gradients"
        assert res["n_steps"] == 20
        assert res["baseline"] == "blur"
        assert res["quadrature"] == "gauss_legendre"
        assert res["relative_delta"] < 1e-2
        assert res["visualization_space"] == "original"
        assert base64.b64decode(res["heatmap_b64"])[:1] == b"\x89"
        assert base64.b64decode(res["original_overlay_b64"])[:1] == b"\x89"

    # Global IG works on TorchScript
    res_global = explainer.global_explain(
        scripted, [img, img], n_samples=2, method="integrated_gradients", n_steps=10
    )
    assert "error" not in res_global, res_global
    assert res_global["method"] == "integrated_gradients_global"
    assert res_global["sample_count"] == 2


def test_format_ig_display_heatmap_clips_outliers_and_normalizes():
    attr = torch.zeros((1, 32, 32), dtype=torch.float32)
    attr[0, 10:18, 10:18] = 1.0
    attr[0, 0, 0] = 100.0  # extreme single-pixel gradient spike
    hm = format_ig_display_heatmap(attr, display_sigma=1.5, percentile_clip=99.0)
    assert hm.shape == (32, 32)
    assert hm.dtype == np.float32
    assert float(hm.min()) >= 0.0
    assert float(hm.max()) <= 1.0
    # Thanks to 99th-percentile clipping, the main region stays bright rather than crushed to ~0.01
    assert float(hm[14, 14]) > 0.5


def test_thread_context_labels_integrated_gradients_overlay():
    from langchain_core.messages import HumanMessage, ToolMessage
    from PIL import Image
    from src.agent.thread_context import _extract_gefa_overlay_from_messages

    ov_buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 60, 20)).save(ov_buf, format="PNG")
    ov_b64 = base64.b64encode(ov_buf.getvalue()).decode("ascii")

    msgs = [
        HumanMessage(content="Explain this image using integrated gradients"),
        ToolMessage(
            content=json.dumps(
                {
                    "method": "integrated_gradients",
                    "predicted_label": "Cat",
                    "original_overlay_b64": ov_b64,
                }
            ),
            tool_call_id="call_ig",
            name="get_local_explanation",
        ),
    ]
    found = _extract_gefa_overlay_from_messages(msgs, 0, "Explain using integrated gradients")
    assert found is not None
    assert found[0] == ov_b64
    assert found[1]["method"] == "integrated_gradients"
