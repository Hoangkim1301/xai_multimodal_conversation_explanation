"""Unit tests for GEFA proxy-gradient feature attribution (ICML 2025)."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from src.xai.gefa import (
    GEFA_QUALITY_BUDGETS,
    GEFA4Image,
    build_score_fn,
    gaussian_blur_2d,
    get_ranked_pseudo_uniform,
)
from src.xai.image import ImageExplainer


class _ToyLinearClassifier(torch.nn.Module):
    """Exact linear classifier where each pixel in an 8x8 ones image has Shapley value 1/64."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = x.flatten(1).mean(1)
        return torch.stack((score, -score), dim=1)


class _QuadrantClassifier(torch.nn.Module):
    """Toy classifier driven by the top-left quadrant of an image."""

    def __init__(self):
        super().__init__()
        self.classes_ = ["background", "top_left_active"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        top_left = x[:, :, : h // 2, : w // 2].mean(dim=(1, 2, 3))
        rest = x[:, :, h // 2 :, w // 2 :].mean(dim=(1, 2, 3))
        score = (top_left - rest) * 8.0
        return torch.stack([-score, score], dim=1)


def test_ranked_pseudo_uniform_is_strictly_in_unit_half_open_interval():
    gen = torch.Generator().manual_seed(42)
    vals = get_ranked_pseudo_uniform(1000, generator=gen)
    assert vals.shape == (1000,)
    assert float(vals.min()) >= 0.0
    assert float(vals.max()) < 1.0


def test_gefa_completeness_for_independent_and_cardinality_preserving_smoothed_masks():
    """Verify Algorithm 2 + Eq. 9 completeness (~1.0) for BOTH independent and smoothed masks."""
    model = _ToyLinearClassifier()
    x = torch.ones((1, 1, 8, 8), dtype=torch.float32)

    # 1. Default fixed_grid + unbiased path control variate h(gamma) = gamma - 0.5
    # (Under fixed_grid, interior gammas never hit k=0 or k=p so paper_eq9 shifts sum by -beta,
    # whereas h(gamma) is strictly zero-mean pointwise at every gamma.)
    gefa_smooth_fg = GEFA4Image(
        sample_num=10000,
        input_size=(1, 8, 8),
        baseline="zero",
        filter_w=7,
        filter_s=2.0,
        control_variate="path",
        include_endpoints=True,
        seed=42,
        use_cache=False,
    )
    assert gefa_smooth_fg.path_sampling == "fixed_grid"
    sum_smooth_fg = float(gefa_smooth_fg.explain(model, x, target_class=0).sum().item())
    assert abs(sum_smooth_fg - 1.0) < 0.05, (
        f"Smoothed fixed_grid path CV expected ~1.0, got {sum_smooth_fg:.4f}"
    )

    # 1b. Smoothed masks + stratified path sampling + Paper Eq. 9 (endpoints at 1/(p+1))
    gefa_smooth = GEFA4Image(
        sample_num=10000,
        input_size=(1, 8, 8),
        baseline="zero",
        filter_w=7,
        filter_s=2.0,
        control_variate="paper_eq9",
        path_sampling="stratified",
        include_endpoints=True,
        seed=42,
        use_cache=False,
    )
    attr_smooth = gefa_smooth.explain(model, x, target_class=0)
    sum_smooth = float(attr_smooth.sum().item())
    assert abs(sum_smooth - 1.0) < 0.05, f"Smoothed Eq.9 expected ~1.0, got {sum_smooth:.4f}"

    # 2. Smoothed masks + path CV & no CV must also stay near 1.0 (not collapse to 0.03 / 0.25!)
    gefa_smooth_path = GEFA4Image(
        sample_num=10000,
        input_size=(1, 8, 8),
        baseline="zero",
        filter_w=7,
        filter_s=2.0,
        control_variate="path",
        path_sampling="stratified",
        include_endpoints=True,
        seed=42,
        use_cache=False,
    )
    sum_smooth_path = float(gefa_smooth_path.explain(model, x, target_class=0).sum().item())
    assert abs(sum_smooth_path - 1.0) < 0.05, f"Smoothed path CV got {sum_smooth_path:.4f}"

    # 3. Independent masks (filter_w=1) + Paper Eq. 9
    gefa_ind = GEFA4Image(
        sample_num=10000,
        input_size=(1, 8, 8),
        baseline="zero",
        filter_w=1,
        control_variate="paper_eq9",
        path_sampling="stratified",
        include_endpoints=True,
        seed=42,
        use_cache=False,
    )
    sum_ind = float(gefa_ind.explain(model, x, target_class=0).sum().item())
    assert abs(sum_ind - 1.0) < 0.12, f"Independent Eq.9 got {sum_ind:.4f}"

    # 4. Paper Eq. 9 endpoint condition h(0) == h(p) == 0.0
    masks = torch.zeros((3, 1, 4, 4), dtype=torch.bool)
    masks[1, 0, 0, 0] = True
    masks[2] = True
    h_eq9 = GEFA4Image._get_control_variate(masks)
    assert float(h_eq9[0]) == 0.0
    assert abs(float(h_eq9[1]) - (1.0 / 16.0 - 0.5)) < 1e-6
    assert float(h_eq9[2]) == 0.0


def test_gefa_irrelevant_features_linear_weights_interaction_and_deletion():
    """Verify irrelevant features, linear weights, interaction, and deletion faithfulness."""

    # 1. Irrelevant (dummy) feature test: model only uses left half (cols 0..3)
    def left_only_score(imgs: torch.Tensor) -> torch.Tensor:
        return imgs[:, :, :, :4].mean(dim=(1, 2, 3))

    x = torch.ones((1, 1, 8, 8), dtype=torch.float32)
    gefa = GEFA4Image(
        sample_num=4000,
        input_size=(1, 8, 8),
        baseline="zero",
        filter_w=1,
        control_variate="paper_eq9",
        path_sampling="stratified",
        include_endpoints=True,
        seed=123,
        use_cache=False,
    )
    attr_left = gefa.explain(None, x, score_fn=left_only_score)
    left_sum = float(attr_left[0, :, :4].sum().item())
    right_sum = float(attr_left[0, :, 4:].sum().item())
    assert abs(left_sum - 1.0) < 0.10, f"Active half should sum to ~1.0, got {left_sum:.4f}"
    assert abs(right_sum) < 0.10, f"Dummy half should sum to ~0.0, got {right_sum:.4f}"

    # 2. Unequal linear weights test: f(x) = sum(w * x)
    weights = torch.linspace(0.0, 2.0, 64).reshape(1, 1, 8, 8)
    weights = weights / weights.sum()

    def linear_score(imgs: torch.Tensor) -> torch.Tensor:
        return (imgs * weights).sum(dim=(1, 2, 3))

    attr_lin = gefa.explain(None, x, score_fn=linear_score)
    corr = float(torch.corrcoef(torch.stack([attr_lin.flatten(), weights.flatten()]))[0, 1].item())
    assert corr > 0.90, f"Expected linear-weight correlation > 0.90, got {corr:.4f}"

    # 3. Feature interaction test: f(x) = mean(top-left) * mean(bottom-right)
    def interaction_score(imgs: torch.Tensor) -> torch.Tensor:
        tl = imgs[:, :, :4, :4].mean(dim=(1, 2, 3))
        br = imgs[:, :, 4:, 4:].mean(dim=(1, 2, 3))
        return tl * br

    attr_inter = gefa.explain(None, x, score_fn=interaction_score)
    tl_sum = float(attr_inter[0, :4, :4].sum().item())
    br_sum = float(attr_inter[0, 4:, 4:].sum().item())
    inactive_sum = float(attr_inter[0, :4, 4:].sum().item() + attr_inter[0, 4:, :4].sum().item())
    assert abs(tl_sum - 0.5) < 0.12
    assert abs(br_sum - 0.5) < 0.12
    assert abs(inactive_sum) < 0.12

    # 4. Deletion faithfulness: masking top-attributed pixels drops score more than bottom pixels
    flat_attr = attr_left.flatten()
    top_idx = torch.topk(flat_attr, k=16).indices
    bot_idx = torch.topk(-flat_attr, k=16).indices
    x_del_top = x.clone().flatten()
    x_del_top[top_idx] = 0.0
    x_del_bot = x.clone().flatten()
    x_del_bot[bot_idx] = 0.0
    score_del_top = float(left_only_score(x_del_top.reshape_as(x)).item())
    score_del_bot = float(left_only_score(x_del_bot.reshape_as(x)).item())
    assert score_del_top < score_del_bot - 0.25


def test_gefa_universal_classifier_adapters_and_output_types():
    x = torch.zeros((1, 3, 16, 16), dtype=torch.float32)
    x[:, :, :8, :8] = 1.0

    # 1. Probabilities classifier must NOT apply softmax twice!
    class ProbaAdapter:
        def predict_proba(self, imgs_np: np.ndarray) -> np.ndarray:
            p1 = np.clip(imgs_np[:, :, :8, :8].mean(axis=(1, 2, 3)), 0.0, 1.0)
            return np.stack([1.0 - p1, p1], axis=1).astype(np.float32)

    score_prob = build_score_fn(ProbaAdapter(), target_class=1, score_mode="prob")
    val = float(score_prob(x).item())
    # If softmax were wrongly applied twice, [0.0, 1.0] would become ~0.731 instead of 1.0!
    assert abs(val - 1.0) < 1e-5, f"Double-softmax detected: expected 1.0, got {val}"

    # 2. Binary single logit classifier
    def binary_logit_model(imgs: torch.Tensor) -> torch.Tensor:
        return (imgs[:, :, :8, :8].mean(dim=(1, 2, 3)) - 0.5) * 6.0

    s_bin = build_score_fn(
        binary_logit_model, target_class=1, score_mode="prob", output_type="binary_logit"
    )
    assert float(s_bin(x).item()) > 0.94

    # 3. Log-probabilities classifier
    def log_prob_model(imgs: torch.Tensor) -> torch.Tensor:
        logits = torch.stack(
            [
                -imgs[:, :, :8, :8].mean(dim=(1, 2, 3)) * 4.0,
                imgs[:, :, :8, :8].mean(dim=(1, 2, 3)) * 4.0,
            ],
            dim=1,
        )
        return torch.log_softmax(logits, dim=1)

    s_lp = build_score_fn(
        log_prob_model, target_class=1, score_mode="prob", output_type="log_probabilities"
    )
    assert float(s_lp(x).item()) > 0.99

    # 4. HuggingFace-style output object with .logits + contrastive mode
    def hf_like_model(imgs: torch.Tensor):
        score = imgs[:, :, :8, :8].mean(dim=(1, 2, 3)) * 5.0
        return SimpleNamespace(logits=torch.stack([-score, score], dim=1))

    gefa = GEFA4Image(
        sample_num=64,
        input_size=(3, 16, 16),
        baseline="mean",
        filter_w=5,
        seed=7,
        use_cache=False,
    )
    attr_hf = gefa.explain(
        hf_like_model,
        x,
        target_class=1,
        score_mode="contrast_source_minus_target",
        contrast_class=0,
    )
    assert float(attr_hf[0, :8, :8].mean()) > float(attr_hf[0, 8:, 8:].mean())

    # Invalid target_class must raise ValueError rather than silently falling back
    with pytest.raises(ValueError):
        gefa.explain(hf_like_model, x, target_class=99)


def test_gefa4image_antithetic_masks_and_quality_modes():
    assert GEFA_QUALITY_BUDGETS["fast"] == 256
    assert GEFA_QUALITY_BUDGETS["standard"] == 1024

    gefa_img = GEFA4Image(
        sample_num=8, input_size=(3, 224, 224), baseline="blur", seed=1, use_cache=False
    )
    assert gefa_img.path_sampling == "fixed_grid"
    assert gefa_img.filter_w == 51
    assert gefa_img.filter_s == 11.0

    gefa = GEFA4Image(sample_num=32, input_size=(3, 16, 16), baseline="blur", filter_w=7, seed=1)
    assert gefa.path_sampling == "fixed_grid"
    assert len(gefa.masks) == 32
    assert gefa.actual_sample_num == 32
    assert len(gefa.paths) == 32
    assert gefa.mask_weights.shape == (32, 1, 16, 16)
    assert torch.equal(gefa.masks[:16], ~gefa.masks[16:])


def test_gefa4image_explains_eager_and_torchscript_models():
    model = _QuadrantClassifier()
    scripted = torch.jit.script(model)

    x = torch.zeros((1, 3, 16, 16), dtype=torch.float32)
    x[:, :, :8, :8] = 1.0

    gefa = GEFA4Image(sample_num=64, input_size=(3, 16, 16), baseline="zero", filter_w=5, seed=3)
    attr, enhanced = gefa.explain(model, x, target_class=1, visual_enhanced=True)
    assert attr.shape == (1, 16, 16)
    assert enhanced.shape == (1, 16, 16)
    assert float(attr[0, :8, :8].mean()) > float(attr[0, 8:, 8:].mean())

    scripted_attr = gefa.explain(scripted, x, target_class=1, visual_enhanced=False)
    assert scripted_attr.shape == (1, 16, 16)


def test_image_explainer_gefa_and_auto_methods():
    model = _QuadrantClassifier()
    scripted = torch.jit.script(model)
    x = torch.rand((1, 3, 16, 16), dtype=torch.float32)

    explainer = ImageExplainer()
    res_auto = explainer.explain(model, x, method="auto", sample_num=32)
    assert "error" not in res_auto, res_auto
    assert res_auto["method"] == "gefa"
    assert res_auto["sample_num"] == 32
    assert res_auto["control_variate"] == "paper_eq9"
    assert base64.b64decode(res_auto["heatmap_b64"])[:1] == b"\x89"

    res_scripted = explainer.explain(scripted, x, method="gefa", sample_num=32)
    assert "error" not in res_scripted, res_scripted
    assert res_scripted["method"] == "gefa"

    res_global = explainer.global_explain(scripted, [x, x], n_samples=2, sample_num=32)
    assert "error" not in res_global, res_global
    assert res_global["method"] == "gefa_global"
    assert res_global["sample_count"] == 2


def test_gaussian_blur_2d_preserves_shape_and_constant_fields():
    const = torch.full((2, 3, 12, 12), 0.75, dtype=torch.float32)
    blurred = gaussian_blur_2d(const, kernel_w=5, sigma=2.0)
    assert blurred.shape == const.shape
    assert torch.allclose(blurred, const, atol=1e-5)


def test_compose_original_and_heatmap_side_by_side_panel_for_vlm():
    import io
    import json

    from langchain_core.messages import HumanMessage, ToolMessage
    from PIL import Image
    from src.agent.thread_context import (
        _extract_gefa_overlay_from_messages,
        compose_original_and_heatmap_image,
    )

    orig_buf = io.BytesIO()
    Image.new("RGB", (64, 64), (30, 80, 140)).save(orig_buf, format="PNG")
    ov_buf = io.BytesIO()
    Image.new("RGB", (64, 64), (220, 40, 20)).save(ov_buf, format="PNG")
    ov_b64 = base64.b64encode(ov_buf.getvalue()).decode("ascii")

    composite_bytes = compose_original_and_heatmap_image(orig_buf.getvalue(), ov_b64)
    comp = Image.open(io.BytesIO(composite_bytes))
    # Side-by-side panel must be wider than 2 * panel_height and include header
    assert comp.width > comp.height
    assert comp.height == 128 + 30

    msgs = [
        HumanMessage(content="Why did the model predict Cat?"),
        ToolMessage(
            content=json.dumps(
                {
                    "method": "gefa",
                    "predicted_label": "Cat",
                    "original_overlay_b64": ov_b64,
                }
            ),
            tool_call_id="call_1",
            name="get_local_explanation",
        ),
    ]
    found = _extract_gefa_overlay_from_messages(msgs, 0, "Why did the model predict Cat?")
    assert found is not None
    assert found[0] == ov_b64
    assert found[1]["predicted_label"] == "Cat"
