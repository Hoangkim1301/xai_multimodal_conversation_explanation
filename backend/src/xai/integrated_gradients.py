"""Integrated Gradients feature attribution for PyTorch and TorchScript image classifiers.

Implements Sundararajan, Taly, and Yan (ICML 2017), "Axiomatic Attribution for Deep Networks"
(https://arxiv.org/abs/1703.01365):

    IG_i(x) = (x_i - x'_i) * integral_0^1 (d F(x' + alpha * (x - x')) / d x_i) d alpha

Key properties:
- **Exact Gauss-Legendre quadrature** on [0, 1] by default (plus ``riemann_midpoint`` and
  ``riemann_trapezoid``), yielding tight satisfaction of the Completeness axiom
  ``sum(IG(x)) == F(x) - F(x')`` with an explicit ``convergence_delta`` diagnostic.
- **Eager PyTorch and TorchScript compatible**: differentiates strictly with respect to the
  input tensor via ``torch.autograd.grad`` (no internal layer hooks required).
- **Universal classifier score adapter**: reuses ``extract_model_scores`` and ``build_score_fn``
  for logits, binary logits, probabilities, log-probabilities, contrastive margins, or custom
  differentiable ``score_fn``.
- **Flexible baselines**: ``blur`` (default 31x31 sigma=5.0 Gaussian blur), ``zero``,
  ``black`` (per-image minimum intensity), ``mean``, ``random``, scalar, channel tuple, or Tensor.
- **Optional SmoothGrad-IG**: set ``n_noise_samples > 1`` to average Integrated Gradients across
  Gaussian-perturbed inputs while preserving exact per-sample attribution math.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.xai.gefa import (
    _adapt_kernel_size,
    build_score_fn,
    extract_model_scores,
    gaussian_blur_2d,
    get_model_device,
    get_model_dtype,
)

SUPPORTED_IG_QUADRATURES = ("gauss_legendre", "riemann_midpoint", "riemann_trapezoid")


@dataclass(frozen=True)
class IntegratedGradientsResult:
    """Structured attribution output including exact Completeness diagnostics."""

    spatial_attribution: torch.Tensor  # (1, H, W) channel-summed exact IG
    channel_attribution: torch.Tensor  # (C, H, W) exact per-pixel IG
    predicted_class: int
    target_class: int
    target_score: float
    baseline_score: float
    convergence_delta: float
    relative_delta: float
    n_steps: int
    quadrature: str
    baseline_kind: str


def _quadrature_nodes_and_weights(n_steps: int, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Return quadrature nodes alpha in [0, 1] and positive weights summing to 1."""
    m = max(2, int(n_steps))
    if method == "gauss_legendre":
        nodes_m1_1, weights_m1_1 = np.polynomial.legendre.leggauss(m)
        alphas = 0.5 * (nodes_m1_1 + 1.0)
        weights = 0.5 * weights_m1_1
        return alphas.astype(np.float64), weights.astype(np.float64)
    if method == "riemann_midpoint":
        alphas = (np.arange(m, dtype=np.float64) + 0.5) / float(m)
        weights = np.full(m, 1.0 / float(m), dtype=np.float64)
        return alphas, weights
    if method == "riemann_trapezoid":
        alphas = np.linspace(0.0, 1.0, m, dtype=np.float64)
        weights = np.full(m, 1.0 / float(m - 1), dtype=np.float64)
        weights[0] *= 0.5
        weights[-1] *= 0.5
        return alphas, weights
    raise ValueError(
        f"Unsupported IG quadrature '{method}'. Choose from {SUPPORTED_IG_QUADRATURES}."
    )


def format_ig_display_heatmap(
    spatial_attr: torch.Tensor,
    *,
    positive_only: bool = True,
    display_sigma: float = 2.0,
    percentile_clip: float = 99.0,
) -> np.ndarray:
    """Convert raw signed IG spatial attributions (1, H, W) into a clean [0, 1] display map.

    Raw pixel gradients often contain isolated extreme pixels that compress the colormap.
    Applying optional gentle Gaussian display smoothing and 99th-percentile clipping produces
    readable overlays while keeping ``spatial_attribution`` untouched for quantitative checks.
    """
    attr = spatial_attr.detach().cpu().float()
    if attr.dim() == 2:
        attr = attr.unsqueeze(0)
    if attr.dim() != 3:
        raise ValueError(f"Expected 2D or 3D spatial attribution, got shape {tuple(attr.shape)}.")

    if positive_only:
        display = torch.relu(attr)
        if float(display.max().item()) <= 1e-12:
            display = attr.abs()
    else:
        display = attr.abs()

    _, h, w = display.shape
    if display_sigma > 0.0 and min(h, w) >= 8:
        scaled_sigma = float(display_sigma) * min(1.0, min(h, w) / 64.0)
        kernel_w = _adapt_kernel_size(int(round(scaled_sigma * 4.0)) | 1, h, w)
        if kernel_w >= 3 and scaled_sigma > 0.0:
            display = gaussian_blur_2d(display.unsqueeze(0), kernel_w, scaled_sigma).squeeze(0)

    arr = display.squeeze(0).numpy().astype(np.float32)
    arr = np.maximum(arr, 0.0)
    if arr.size == 0 or float(arr.max()) <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)

    if 0.0 < percentile_clip < 100.0:
        cap = float(np.percentile(arr, percentile_clip))
        if cap > 1e-12:
            arr = np.clip(arr, 0.0, cap)

    max_val = float(arr.max())
    if max_val > 1e-12:
        arr = arr / max_val
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


class IntegratedGradients4Image:
    """Exact Integrated Gradients explainer for PyTorch and TorchScript image classifiers."""

    def __init__(
        self,
        n_steps: int = 50,
        baseline: Any = "blur",
        *,
        quadrature: str = "gauss_legendre",
        batch_size: int = 16,
        n_noise_samples: int = 1,
        noise_std: float = 0.1,
        seed: int | None = None,
    ):
        if quadrature not in SUPPORTED_IG_QUADRATURES:
            raise ValueError(
                f"Unsupported IG quadrature '{quadrature}'. Choose from {SUPPORTED_IG_QUADRATURES}."
            )
        self.n_steps = max(2, int(n_steps))
        self.baseline = "blur" if baseline is None else baseline
        self.quadrature = quadrature
        self.batch_size = max(1, int(batch_size))
        self.n_noise_samples = max(1, int(n_noise_samples))
        self.noise_std = max(0.0, float(noise_std))
        self.seed = seed

        self.blur_w = 31
        self.blur_s = 5.0

    def _resolve_baseline(
        self, x: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, str]:
        """Build a baseline tensor x' matching x's shape, device, and dtype."""
        if isinstance(self.baseline, str):
            kind = self.baseline.strip().lower()
            if kind == "blur":
                h, w = int(x.shape[-2]), int(x.shape[-1])
                bw = _adapt_kernel_size(self.blur_w, h, w)
                if bw <= 1:
                    return torch.zeros_like(x), "zero"
                return gaussian_blur_2d(x, bw, self.blur_s).detach(), "blur"
            if kind == "zero":
                return torch.zeros_like(x), "zero"
            if kind == "black":
                # In normalized ImageNet tensors, the minimum pixel value corresponds to black.
                min_val = x.amin(dim=(-2, -1), keepdim=True)
                return min_val.expand_as(x).clone().detach(), "black"
            if kind == "mean":
                return x.mean(dim=(-2, -1), keepdim=True).expand_as(x).clone().detach(), "mean"
            if kind == "random":
                std = x.std().clamp_min(1e-3)
                mean = x.mean()
                noise = torch.randn(x.shape, dtype=x.dtype, device="cpu", generator=generator).to(
                    device=x.device
                )
                return (mean + std * noise).detach(), "random"
            raise ValueError(
                f"Unsupported Integrated Gradients baseline '{self.baseline}'. "
                "Choose from 'blur', 'zero', 'black', 'mean', 'random', "
                "or pass a scalar/tuple/Tensor."
            )

        if isinstance(self.baseline, (int, float)):
            return torch.full_like(x, float(self.baseline)), "constant"
        if isinstance(self.baseline, tuple):
            vals = torch.tensor(self.baseline, dtype=x.dtype, device=x.device).reshape(
                1, len(self.baseline), 1, 1
            )
            return vals.expand_as(x).clone().detach(), "channel_constant"
        if isinstance(self.baseline, torch.Tensor):
            b = self.baseline.to(device=x.device, dtype=x.dtype)
            if b.dim() == 3:
                b = b.unsqueeze(0)
            return b.expand_as(x).clone().detach(), "tensor"
        raise ValueError(f"Unsupported Integrated Gradients baseline type: {type(self.baseline)!r}")

    def explain(
        self,
        model: Any,
        x: torch.Tensor,
        target_class: int | None = None,
        *,
        score_mode: str = "logit",
        contrast_class: int | None = None,
        output_type: str = "auto",
        score_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | IntegratedGradientsResult:
        """Compute Integrated Gradients attribution map for one image tensor (1, C, H, W).

        Returns exact channel-summed spatial attribution ``(1, H, W)`` by default, or an
        :class:`IntegratedGradientsResult` containing per-channel attributions and Completeness
        diagnostics when ``return_details=True``.
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() != 4 or x.shape[0] != 1:
            raise ValueError(
                "Integrated Gradients expects a single 4D image tensor (1, C, H, W), "
                f"got {tuple(x.shape)}."
            )

        was_training = getattr(model, "training", None)
        if hasattr(model, "eval") and callable(model.eval):
            model.eval()

        try:
            device = get_model_device(model, fallback=x.device)
            dtype = get_model_dtype(
                model, fallback=x.dtype if x.is_floating_point() else torch.float32
            )
            x_clean = x.detach().to(device=device, dtype=dtype)

            generator: torch.Generator | None = None
            if self.seed is not None:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(int(self.seed))

            baseline, baseline_kind = self._resolve_baseline(x_clean, generator=generator)

            with torch.no_grad():
                if score_fn is None:
                    raw_out, resolved_type = extract_model_scores(
                        model, x_clean, output_type=output_type
                    )
                    if resolved_type == "labels":
                        raise ValueError(
                            "Integrated Gradients requires a differentiable model; hard-label "
                            "classifiers are not differentiable (use 'gefa' or 'occlusion')."
                        )
                    if resolved_type == "binary_logit":
                        predicted_class = 1 if float(raw_out[0].item()) >= 0.0 else 0
                    else:
                        predicted_class = int(raw_out.argmax(dim=1).item())

                    used_target = predicted_class if target_class is None else int(target_class)
                    if resolved_type != "binary_logit" and (
                        used_target < 0 or used_target >= raw_out.shape[1]
                    ):
                        raise ValueError(
                            f"Invalid target_class={used_target} for classifier with "
                            f"{raw_out.shape[1]} classes."
                        )
                    eval_score = build_score_fn(
                        model,
                        used_target,
                        score_mode=score_mode,
                        contrast_class=contrast_class,
                        output_type=resolved_type,
                    )
                else:
                    predicted_class = 0 if target_class is None else int(target_class)
                    used_target = predicted_class
                    eval_score = score_fn

                target_score = float(eval_score(x_clean).reshape(-1)[0].item())
                baseline_score = float(eval_score(baseline).reshape(-1)[0].item())

            alphas_np, weights_np = _quadrature_nodes_and_weights(self.n_steps, self.quadrature)
            alphas = torch.from_numpy(alphas_np).to(device=device, dtype=dtype)
            weights = torch.from_numpy(weights_np).to(device=device, dtype=torch.float64)

            total_attr = torch.zeros(x_clean.shape[1:], dtype=torch.float64, device="cpu")
            x_range = float((x_clean.max() - x_clean.min()).clamp_min(1e-3).item())

            for _noise_idx in range(self.n_noise_samples):
                if self.n_noise_samples == 1 or self.noise_std <= 0.0:
                    x_cur = x_clean
                    b_cur = baseline
                else:
                    eps = torch.randn(
                        x_clean.shape, dtype=dtype, device="cpu", generator=generator
                    ).to(device=device) * (self.noise_std * x_range)
                    x_cur = (x_clean + eps).detach()
                    b_cur = baseline

                diff = (x_cur - b_cur).detach()
                weighted_grad_sum = torch.zeros(
                    x_clean.shape[1:], dtype=torch.float64, device="cpu"
                )

                with torch.enable_grad():
                    for start in range(0, self.n_steps, self.batch_size):
                        end = min(start + self.batch_size, self.n_steps)
                        a_batch = alphas[start:end].reshape(-1, 1, 1, 1)
                        w_batch = weights[start:end].reshape(-1, 1, 1, 1)

                        interp = (b_cur + a_batch * diff).detach().requires_grad_(True)
                        scores = eval_score(interp)
                        if not isinstance(scores, torch.Tensor) or not scores.requires_grad:
                            raise RuntimeError(
                                "Model output is not differentiable with respect to the input "
                                "tensor; use a black-box method such as 'gefa' or 'occlusion'."
                            )

                        grads = torch.autograd.grad(
                            scores.reshape(-1).sum(),
                            interp,
                            retain_graph=False,
                            create_graph=False,
                        )[0]
                        weighted_grad_sum += (
                            grads.detach().to(dtype=torch.float64, device="cpu") * w_batch.cpu()
                        ).sum(dim=0)

                sample_attr = (
                    diff[0].detach().to(dtype=torch.float64, device="cpu") * weighted_grad_sum
                )
                total_attr += sample_attr

            channel_attr = (total_attr / float(self.n_noise_samples)).to(torch.float32)  # (C, H, W)
            spatial_attr = channel_attr.sum(dim=0, keepdim=True)  # (1, H, W)

            expected_diff = target_score - baseline_score
            actual_sum = float(channel_attr.to(torch.float64).sum().item())
            convergence_delta = abs(actual_sum - expected_diff)
            relative_delta = convergence_delta / max(abs(expected_diff), 1e-6)

            if not return_details:
                return spatial_attr

            return IntegratedGradientsResult(
                spatial_attribution=spatial_attr,
                channel_attribution=channel_attr,
                predicted_class=predicted_class,
                target_class=used_target,
                target_score=target_score,
                baseline_score=baseline_score,
                convergence_delta=convergence_delta,
                relative_delta=relative_delta,
                n_steps=self.n_steps,
                quadrature=self.quadrature,
                baseline_kind=baseline_kind,
            )
        finally:
            if was_training is True and hasattr(model, "train") and callable(model.train):
                model.train(True)
