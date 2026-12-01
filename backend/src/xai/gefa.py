"""GEFA: A General Feature Attribution Framework Using Proxy Gradient Estimation (ICML 2025).

Adapted from Cai et al., ICML 2025 (https://proceedings.mlr.press/v267/cai25a.html,
https://github.com/caiy0220/GEFA):

- **Algorithm 2 cardinality-preserving smoothed mask sampling**:
  1. Draws i.i.d. uniform noise and determines the exact Binomial(p, gamma) present-feature
     count ``k = sum(raw < gamma)`` *before* spatial smoothing.
  2. Applies 2D separable Gaussian smoothing (when ``filter_w > 1``), ranks the smoothed
     pixels per mask, and selects the ``k`` lowest-ranked pixels so spatial coherence is
     achieved while preserving the exact Binomial(p, gamma) mask-cardinality distribution.
  3. Pairs each draw ``(M, gamma)`` with its antithetic complement ``(~M, 1 - gamma)``.
- **Equation 9 control variate** (default ``control_variate="paper_eq9"``):
  ``h(k) = k / p - 0.5`` for ``0 < k < p`` and ``h(0) = h(p) = 0`` with ``include_endpoints=True``.
  Also exposes ``control_variate="none"`` and experimental ``control_variate="path"``
  (``h(gamma) = gamma - 0.5``).
- **Streaming batched aggregation**: stores only compact boolean masks ``(N, 1, H, W)`` and
  path scalars ``(N, 1, 1, 1)``, computing proxy gradient weights and weighted sums in batches
  to avoid multi-GB intermediate ``mask_weights`` / ``ges`` allocations at high query budgets.
- **Universal black-box classifier adapter**: explicitly handles multiclass logits, single
  binary logits, probabilities (without double-softmax), log-probabilities, and hard labels,
  with selectable score objectives (``logit``, ``prob``, ``contrast_source_minus_target``,
  ``contrast_target_minus_source``) or custom ``score_fn``.
"""

from __future__ import annotations

import contextlib
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

GEFA_QUALITY_BUDGETS: dict[str, int] = {
    "fast": 256,
    "standard": 1024,
    "high": 5000,
    "research": 10000,
}

SUPPORTED_CONTROL_VARIATES = ("paper_eq9", "none", "path")
SUPPORTED_PATH_SAMPLINGS = ("fixed_grid", "stratified")
SUPPORTED_OUTPUT_TYPES = (
    "auto",
    "logits",
    "binary_logit",
    "probabilities",
    "log_probabilities",
    "labels",
)
SUPPORTED_SCORE_MODES = (
    "logit",
    "prob",
    "contrast_source_minus_target",
    "contrast_target_minus_source",
)

_MAX_MASK_CACHE_ENTRIES = 16
_MAX_MASK_CACHE_BYTES = 128 * 1024 * 1024  # 128 MiB ceiling across cached boolean masks
_MASK_CACHE_LOCK = threading.Lock()
_MASK_CACHE: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, int]] = OrderedDict()
_MASK_CACHE_TOTAL_BYTES = 0


def _adapt_kernel_size(requested_w: int, height: int, width: int) -> int:
    """Return an odd Gaussian kernel width valid for (height, width)."""
    if requested_w <= 1:
        return 1
    max_odd = min(height, width)
    if max_odd % 2 == 0:
        max_odd -= 1
    if max_odd < 3:
        return 1
    w = min(requested_w, max_odd)
    return w if w % 2 == 1 else w - 1


def gaussian_blur_2d(x: torch.Tensor, kernel_w: int, sigma: float) -> torch.Tensor:
    """Apply a 2D separable Gaussian filter in pure PyTorch (CPU and CUDA compatible)."""
    if kernel_w <= 1 or sigma <= 0:
        return x
    channels = x.shape[1]
    device = x.device
    dtype = x.dtype

    coords = torch.arange(kernel_w, device=device, dtype=torch.float32) - (kernel_w - 1) / 2.0
    kernel_1d = torch.exp(-0.5 * (coords / float(sigma)).square())
    kernel_1d = (kernel_1d / kernel_1d.sum()).to(dtype=dtype)

    pad = kernel_w // 2
    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    weight_h = kernel_1d.view(1, 1, kernel_w, 1).expand(channels, 1, kernel_w, 1)
    weight_w = kernel_1d.view(1, 1, 1, kernel_w).expand(channels, 1, 1, kernel_w)
    out = F.conv2d(padded, weight_h, groups=channels)
    return F.conv2d(out, weight_w, groups=channels)


def get_ranked_pseudo_uniform(
    num: int,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate stratified pseudo-uniform values strictly in [0, 1)."""
    n = max(1, int(num))
    grids = torch.arange(n, device=device, dtype=torch.float32)
    u = torch.rand(n, device=device, dtype=torch.float32, generator=generator)
    return (grids + u) / float(n)


def get_model_device(model: Any, fallback: torch.device | None = None) -> torch.device:
    """Resolve the execution device of an eager Module, ScriptModule, or callable."""
    with contextlib.suppress(Exception):
        params = model.parameters() if hasattr(model, "parameters") else None
        if params is not None:
            first = next(iter(params), None)
            if first is not None:
                return first.device
    return fallback if fallback is not None else torch.device("cpu")


def get_model_dtype(model: Any, fallback: torch.dtype | None = None) -> torch.dtype:
    """Resolve floating-point dtype of a model's parameters, else preserve fallback."""
    with contextlib.suppress(Exception):
        params = model.parameters() if hasattr(model, "parameters") else None
        if params is not None:
            first = next(iter(params), None)
            if first is not None and first.is_floating_point():
                return first.dtype
    return fallback if fallback is not None else torch.float32


def extract_model_scores(
    model: Any,
    imgs: torch.Tensor,
    *,
    output_type: str = "auto",
) -> tuple[torch.Tensor, str]:
    """Universal classifier output adapter returning ``(raw_tensor, resolved_output_type)``.

    Explicitly tracks whether the classifier returned multiclass ``logits``, a single
    ``binary_logit``, ``probabilities`` (avoiding double-softmax), ``log_probabilities``,
    or hard integer ``labels``.
    """
    if output_type not in SUPPORTED_OUTPUT_TYPES:
        raise ValueError(
            f"Unsupported output_type '{output_type}'. Choose from {SUPPORTED_OUTPUT_TYPES}."
        )

    inferred_type = output_type
    if hasattr(model, "predict_scores") and callable(model.predict_scores):
        raw = model.predict_scores(imgs)
    elif callable(model):
        raw = model(imgs)
    elif hasattr(model, "predict_proba") and callable(model.predict_proba):
        raw = model.predict_proba(imgs.detach().cpu().numpy())
        if inferred_type == "auto":
            inferred_type = "probabilities"
    else:
        raise TypeError(
            f"Unsupported classifier type {type(model).__name__}: expected a callable, "
            "PyTorch Module, or adapter with predict_scores/predict_proba."
        )

    if hasattr(raw, "logits"):
        raw = raw.logits
        if inferred_type == "auto":
            inferred_type = "logits"
    elif isinstance(raw, dict) and "logits" in raw:
        raw = raw["logits"]
        if inferred_type == "auto":
            inferred_type = "logits"
    elif isinstance(raw, (tuple, list)) and len(raw) > 0:
        raw = raw[0]

    if isinstance(raw, np.ndarray):
        tensor = torch.from_numpy(raw)
    elif isinstance(raw, torch.Tensor):
        tensor = raw
    else:
        tensor = torch.as_tensor(raw)

    if inferred_type == "labels":
        return tensor.long().reshape(-1), "labels"

    if inferred_type == "auto" and not tensor.is_floating_point():
        return tensor.long().reshape(-1), "labels"

    tensor = tensor.float()
    if inferred_type == "binary_logit":
        return tensor.reshape(-1), "binary_logit"

    if tensor.dim() == 1:
        if inferred_type == "auto":
            if len(imgs) == 1 and tensor.numel() > 1:
                tensor = tensor.unsqueeze(0)
                inferred_type = "logits"
            else:
                return tensor.reshape(-1), "binary_logit"
        else:
            tensor = tensor.unsqueeze(0)

    if tensor.dim() == 2 and tensor.shape[1] == 1 and inferred_type in ("auto", "binary_logit"):
        return tensor.reshape(-1), "binary_logit"

    if tensor.dim() != 2:
        raise ValueError(
            "Classifier score adapter expected 2D output (batch, classes), "
            f"got shape {tuple(tensor.shape)}."
        )

    if inferred_type == "auto":
        inferred_type = "logits"

    return tensor, inferred_type


def _convert_scores_for_mode(
    raw: torch.Tensor,
    resolved_type: str,
    target_class: int,
    score_mode: str,
    contrast_class: int | None = None,
) -> torch.Tensor:
    """Convert raw classifier outputs into a 1D scalar score vector for output_type & mode."""
    if resolved_type == "labels":
        if score_mode in ("contrast_source_minus_target", "contrast_target_minus_source"):
            if contrast_class is None:
                raise ValueError(f"score_mode='{score_mode}' requires contrast_class.")
            is_target = (raw == target_class).float()
            is_contrast = (raw == contrast_class).float()
            return (
                is_target - is_contrast
                if score_mode == "contrast_source_minus_target"
                else is_contrast - is_target
            )
        return (raw == target_class).float()

    if resolved_type == "binary_logit":
        # Treat single scalar logit z as class-1 score; class-0 score is -z.
        if target_class not in (0, 1):
            raise ValueError(
                f"target_class={target_class} is out of range for binary_logit classifier "
                "(expected 0 or 1)."
            )
        if score_mode == "prob":
            p1 = torch.sigmoid(raw)
            return p1 if target_class == 1 else (1.0 - p1)
        scores_2 = torch.stack([-raw, raw], dim=1)
        if score_mode == "logit":
            return scores_2[:, target_class]
        if contrast_class is None:
            raise ValueError(f"score_mode='{score_mode}' requires contrast_class.")
        if contrast_class not in (0, 1):
            raise ValueError(
                f"contrast_class={contrast_class} is out of range for binary_logit classifier."
            )
        return (
            scores_2[:, target_class] - scores_2[:, contrast_class]
            if score_mode == "contrast_source_minus_target"
            else scores_2[:, contrast_class] - scores_2[:, target_class]
        )

    n_classes = raw.shape[1]
    if target_class < 0 or target_class >= n_classes:
        raise ValueError(
            f"target_class={target_class} is out of range for classifier with {n_classes} classes."
        )

    if score_mode == "prob":
        if resolved_type == "probabilities":
            return raw[:, target_class]
        if resolved_type == "log_probabilities":
            return torch.exp(raw[:, target_class])
        return torch.softmax(raw, dim=1)[:, target_class]

    if score_mode == "logit":
        return raw[:, target_class]

    if contrast_class is None:
        raise ValueError(f"score_mode='{score_mode}' requires contrast_class.")
    if contrast_class < 0 or contrast_class >= n_classes:
        raise ValueError(
            f"contrast_class={contrast_class} is out of range for classifier "
            f"with {n_classes} classes."
        )
    if score_mode == "contrast_source_minus_target":
        return raw[:, target_class] - raw[:, contrast_class]
    return raw[:, contrast_class] - raw[:, target_class]


def build_score_fn(
    model: Any,
    target_class: int,
    *,
    score_mode: str = "logit",
    contrast_class: int | None = None,
    output_type: str = "auto",
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a scalar black-box score function s(imgs) -> (B,) for GEFA attribution."""
    mode = (score_mode or "logit").strip().lower()
    if mode not in SUPPORTED_SCORE_MODES:
        raise ValueError(
            f"Unsupported score_mode '{score_mode}'. Choose from {SUPPORTED_SCORE_MODES}."
        )
    if (
        mode in ("contrast_source_minus_target", "contrast_target_minus_source")
        and contrast_class is None
    ):
        raise ValueError(f"score_mode='{mode}' requires contrast_class to be provided.")

    def _score(imgs: torch.Tensor) -> torch.Tensor:
        raw, resolved_type = extract_model_scores(model, imgs, output_type=output_type)
        return _convert_scores_for_mode(
            raw,
            resolved_type,
            target_class=target_class,
            score_mode=mode,
            contrast_class=contrast_class,
        )

    return _score


class GEFA4Image:
    """GEFA proxy-gradient feature attribution for arbitrary image classifiers."""

    def __init__(
        self,
        sample_num: int | None = None,
        input_size: tuple[int, int, int] | list[int] = (3, 224, 224),
        baseline: Any = "blur",
        filter_w: int = 51,
        filter_s: float = 11.0,
        grid_num: int = 10,
        truncation: float = 0.0,
        *,
        quality_mode: str | None = None,
        control_variate: str = "paper_eq9",
        path_sampling: str = "fixed_grid",
        include_endpoints: bool = True,
        seed: int | None = None,
        use_cache: bool = True,
    ):
        if control_variate not in SUPPORTED_CONTROL_VARIATES:
            raise ValueError(
                f"Unsupported control_variate '{control_variate}'. "
                f"Choose from {SUPPORTED_CONTROL_VARIATES}."
            )
        if path_sampling not in SUPPORTED_PATH_SAMPLINGS:
            raise ValueError(
                f"Unsupported path_sampling '{path_sampling}'. "
                f"Choose from {SUPPORTED_PATH_SAMPLINGS}."
            )

        if sample_num is None:
            if quality_mode is not None:
                key = quality_mode.strip().lower()
                if key not in GEFA_QUALITY_BUDGETS:
                    raise ValueError(
                        f"Unsupported quality_mode '{quality_mode}'. "
                        f"Choose from {tuple(GEFA_QUALITY_BUDGETS)}."
                    )
                requested_budget = GEFA_QUALITY_BUDGETS[key]
            else:
                requested_budget = GEFA_QUALITY_BUDGETS["fast"]
        else:
            requested_budget = int(sample_num)

        self.verbose = False
        self.requested_sample_num = max(2, requested_budget)
        # Antithetic sampling pairs each draw (M, gamma) with (~M, 1 - gamma),
        # so the actual query budget is rounded down to an even number >= 2.
        self.sample_num = max(1, self.requested_sample_num // 2)
        self.actual_sample_num = self.sample_num * 2
        self.grid_num = max(2, int(grid_num))
        self.truncation = float(truncation)
        if not (0.0 <= self.truncation < 0.5):
            raise ValueError(f"truncation must be in [0.0, 0.5), got {self.truncation}.")

        self.control_variate = control_variate
        self.flag_cv = control_variate != "none"
        self.path_sampling = path_sampling
        self.include_endpoints = bool(include_endpoints)
        self.seed = seed

        c, h, w = int(input_size[0]), int(input_size[1]), int(input_size[2])
        self.input_size = torch.tensor([c, h, w], dtype=torch.long)
        self.baseline = "zero" if baseline is None else baseline

        requested_filter_w = int(filter_w)
        self.filter_w = _adapt_kernel_size(requested_filter_w, h, w)
        if self.filter_w > 1 and requested_filter_w > self.filter_w:
            self.filter_s = float(filter_s) * (self.filter_w / float(requested_filter_w))
        else:
            self.filter_s = float(filter_s)
        self.blur_w = _adapt_kernel_size(31, h, w)
        self.blur_s = 5.0

        self._generator: torch.Generator | None = None
        if self.seed is not None:
            self._generator = torch.Generator(device="cpu")
            self._generator.manual_seed(int(self.seed))

        cache_key = (
            self.sample_num,
            h,
            w,
            self.filter_w,
            self.filter_s,
            self.grid_num,
            self.truncation,
            self.path_sampling,
            self.include_endpoints,
            self.seed,
        )
        cached = None
        if use_cache:
            with _MASK_CACHE_LOCK:
                entry = _MASK_CACHE.get(cache_key)
                if entry is not None:
                    _MASK_CACHE.move_to_end(cache_key)
                    cached = (entry[0], entry[1])

        if cached is None:
            masks, paths = self._get_init_masks()
            masks, paths = self._mask_path_overlay(masks, paths)
            cached = (masks, paths)
            nbytes = masks.numel() * masks.element_size() + paths.numel() * paths.element_size()
            if use_cache and nbytes <= _MAX_MASK_CACHE_BYTES:
                global _MASK_CACHE_TOTAL_BYTES
                with _MASK_CACHE_LOCK:
                    _MASK_CACHE[cache_key] = (masks, paths, nbytes)
                    _MASK_CACHE.move_to_end(cache_key)
                    _MASK_CACHE_TOTAL_BYTES += nbytes
                    while (
                        len(_MASK_CACHE) > _MAX_MASK_CACHE_ENTRIES
                        or _MASK_CACHE_TOTAL_BYTES > _MAX_MASK_CACHE_BYTES
                    ):
                        _, evicted = _MASK_CACHE.popitem(last=False)
                        _MASK_CACHE_TOTAL_BYTES -= evicted[2]

        self.masks, self.paths = cached

    @property
    def mask_weights(self) -> torch.Tensor:
        """Lazily materialized proxy gradient weights (prefer batched aggregation in explain())."""
        return self._compute_mask_weights(self.masks, self.paths)

    def _get_init_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Algorithm 2 cardinality-preserving mask generation before optional spatial smoothing.

        1. Sample i.i.d. uniform noise ``raw`` and determine the exact Binomial(p, gamma) count
           ``k = sum(raw < gamma)`` BEFORE spatial smoothing.
        2. When ``filter_w > 1``, smooth the noise, rank pixels per mask, and select the ``k``
           lowest-ranked pixels (``ranks < k``) so the exact mask-cardinality distribution is
           preserved while producing spatially coherent blobs.
        3. Return float masks encoded as ``(~hits).float()`` so ``_mask_path_overlay``
           (``masks < paths``) recovers ``hits`` verbatim for any ``paths in (0, 1)``.
        """
        if self.include_endpoints:
            draw_n = self.sample_num
        else:
            num_pixels = int(self.input_size[-2:].prod().item())
            draw_n = int(self.sample_num + 2 * (self.sample_num / max(1, num_pixels) + 4))
            draw_n = max(draw_n, self.sample_num, self.grid_num)

        paths = self._get_paths(draw_n)
        eh, ew = self._get_padded_size()
        noise = torch.rand((draw_n, 1, eh, ew), dtype=torch.float32, generator=self._generator)
        (hl, hr), (wl, wr) = self._get_crop_idx(eh, ew)
        raw = noise[:, :, hl:hr, wl:wr]

        if self.filter_w <= 1:
            return raw, paths

        # Preserve exact Binomial(p, gamma) present-feature count from unsmoothed noise.
        k = (raw < paths).flatten(1).sum(dim=1, keepdim=True)
        smoothed = self._mask_smoothing(noise)[:, :, hl:hr, wl:wr]
        flat = smoothed.flatten(1)
        order = flat.argsort(dim=1)
        ranks = torch.empty_like(order)
        ranks.scatter_(
            1,
            order,
            torch.arange(flat.shape[1], device=flat.device).unsqueeze(0).expand_as(order),
        )
        hits = (ranks < k).reshape_as(raw)
        # Encode binary hits as 0.0 (present) / 1.0 (absent) so `masks < paths` recovers `hits`.
        return (~hits).to(torch.float32), paths

    def explain(
        self,
        m: Any,
        x: torch.Tensor,
        batch_size: int = 64,
        verbose: bool = False,
        target_class: int | None = None,
        visual_enhanced: bool = False,
        *,
        score_mode: str = "logit",
        contrast_class: int | None = None,
        output_type: str = "auto",
        score_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute GEFA attribution map of shape (1, H, W) using streaming batched aggregation.

        Returns pure GEFA feature attribution ``attr`` by default. When
        ``visual_enhanced=True``, returns ``(attr, enhanced)`` where ``enhanced`` is an
        optional intensity-weighted visualization heuristic (not quantitative GEFA attribution).
        """
        was_training = getattr(m, "training", None)
        if hasattr(m, "eval") and callable(m.eval):
            m.eval()

        try:
            device = get_model_device(m, fallback=x.device)
            dtype = get_model_dtype(m, fallback=x.dtype if x.is_floating_point() else torch.float32)
            x = x.to(device=device, dtype=dtype)
            total_n = len(self.masks)
            baseline = self._get_baseline(x)
            if isinstance(baseline, torch.Tensor):
                baseline = baseline.to(device=device, dtype=dtype)

            with torch.no_grad():
                if score_fn is None:
                    raw_out, resolved_type = extract_model_scores(m, x, output_type=output_type)
                    if resolved_type == "labels":
                        lbl = int(raw_out[0].item())
                    elif resolved_type == "binary_logit":
                        lbl = 1 if float(raw_out[0].item()) >= 0.0 else 0
                    else:
                        lbl = int(raw_out.argmax(dim=1).item())
                    used_target = lbl if target_class is None else int(target_class)
                    if resolved_type not in ("labels", "binary_logit") and (
                        used_target < 0 or used_target >= raw_out.shape[1]
                    ):
                        raise ValueError(
                            f"Invalid target_class={used_target} for classifier with "
                            f"{raw_out.shape[1]} classes."
                        )
                    eval_score = build_score_fn(
                        m,
                        used_target,
                        score_mode=score_mode,
                        contrast_class=contrast_class,
                        output_type=resolved_type,
                    )
                else:
                    eval_score = score_fn

                # Pass 1: evaluate black-box scalar fitness f(Q_j) in batches.
                fss_list = []
                for ptr_l in range(0, total_n, batch_size):
                    ptr_r = min(ptr_l + batch_size, total_n)
                    b_masks = self.masks[ptr_l:ptr_r].to(device)
                    queries = self._get_queries(x, baseline, b_masks)
                    scores = eval_score(queries)
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.as_tensor(scores)
                    fss_list.append(scores.float().reshape(-1).detach().cpu())

                fss = torch.cat(fss_list, dim=0)
                adjusted = self._apply_control_variate(fss)

                # Pass 2: streaming batched accumulation of (adjusted_j * w_j) without
                # materializing full (N, 1, H, W) mask_weights or ges tensors.
                h, w = int(self.input_size[-2].item()), int(self.input_size[-1].item())
                acc = torch.zeros((1, h, w), dtype=torch.float64)
                for ptr_l in range(0, total_n, batch_size):
                    ptr_r = min(ptr_l + batch_size, total_n)
                    b_weights = self._compute_mask_weights(
                        self.masks[ptr_l:ptr_r], self.paths[ptr_l:ptr_r]
                    )
                    b_adj = adjusted[ptr_l:ptr_r].reshape((-1, 1, 1, 1))
                    acc += (b_adj * b_weights).sum(dim=0, dtype=torch.float64)

                attr = (acc / float(max(1, total_n))).to(torch.float32)  # (1, H, W)

                if not visual_enhanced:
                    return attr

                diff = (x - baseline)[0].detach().cpu().float().abs()
                enhanced = (attr * diff).mean(dim=0, keepdim=True)
                return attr, enhanced
        finally:
            if was_training is True and hasattr(m, "train") and callable(m.train):
                m.train(True)

    @staticmethod
    def _get_queries(
        x: torch.Tensor, baseline: torch.Tensor | float | int, masks: torch.Tensor
    ) -> torch.Tensor:
        mask_f = masks.to(dtype=x.dtype)
        return mask_f * x + (1.0 - mask_f) * baseline

    def _apply_control_variate(self, fitness: torch.Tensor) -> torch.Tensor:
        adjusted = fitness.float()
        if self.control_variate == "paper_eq9" and len(adjusted) > 2:
            hs = self._get_control_variate(self.masks)
            beta = self._estimate_beta(adjusted, hs)
            if torch.isfinite(beta):
                adjusted = adjusted - hs * beta
        elif self.control_variate == "path" and len(adjusted) > 2:
            hs = self._get_path_control_variate(self.paths)
            beta = self._estimate_beta(adjusted, hs)
            if torch.isfinite(beta):
                adjusted = adjusted - hs * beta
        return adjusted

    def _gradient_estimate(self, fitness: torch.Tensor) -> torch.Tensor:
        adjusted = self._apply_control_variate(fitness)
        return adjusted.reshape((-1, 1, 1, 1)) * self.mask_weights

    @staticmethod
    def _fitness(m: Any, imgs: torch.Tensor, target: int) -> torch.Tensor:
        raw, resolved = extract_model_scores(m, imgs)
        return _convert_scores_for_mode(raw, resolved, target_class=target, score_mode="logit")

    def _get_padded_size(self) -> tuple[int, int]:
        h, w = int(self.input_size[-2].item()), int(self.input_size[-1].item())
        if self.filter_w <= 1:
            return h, w
        return h + self.filter_w - 1, w + self.filter_w - 1

    def _get_crop_idx(self, h: int, w: int) -> tuple[tuple[int, int], tuple[int, int]]:
        if self.filter_w <= 1:
            return (0, h), (0, w)
        half = (self.filter_w - 1) // 2
        return (half, h - half), (half, w - half)

    def _get_paths(self, num_samples: int) -> torch.Tensor:
        range_l, range_r = self.truncation, 1.0 - self.truncation
        if self.path_sampling == "stratified":
            strata = torch.arange(num_samples, dtype=torch.float32)
            jitter = torch.rand(num_samples, dtype=torch.float32, generator=self._generator)
            unit = (strata + jitter) / float(max(1, num_samples))
            gammas = range_l + unit * (range_r - range_l)
            perm = torch.randperm(num_samples, generator=self._generator)
            gammas = gammas[perm].clamp(min=1e-4, max=1.0 - 1e-4)
            return gammas.reshape(-1, 1, 1, 1)

        if self.truncation == 0.0:
            grids = torch.linspace(range_l, range_r, self.grid_num + 2)[1:-1]
        else:
            grids = torch.linspace(range_l, range_r, self.grid_num)

        repeats = num_samples // self.grid_num
        residual = num_samples % self.grid_num
        residual_idxs = torch.randperm(self.grid_num, generator=self._generator)[:residual]
        residual_grids = grids[residual_idxs]

        grids = torch.cat([grids.tile(repeats), residual_grids]).clamp(min=1e-4, max=1.0 - 1e-4)
        return grids.reshape(-1, 1, 1, 1)

    def _mask_smoothing(self, masks: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        if self.filter_w <= 1:
            return masks
        buff = []
        with torch.no_grad():
            for ptr_l in range(0, len(masks), batch_size):
                batch = masks[ptr_l : ptr_l + batch_size]
                buff.append(gaussian_blur_2d(batch, self.filter_w, self.filter_s))
        return torch.cat(buff, dim=0)

    def _mask_path_overlay(
        self, masks: torch.Tensor, paths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hits = masks < paths

        if not self.include_endpoints:
            presence_counts = hits.sum(dim=(1, 2, 3))
            num_features = int(self.input_size[-2:].prod().item())
            valid_mask = (presence_counts > 0) & (presence_counts < num_features)
            valid_idxs = torch.where(valid_mask)[0]
            if len(valid_idxs) < self.sample_num:
                hits = hits[: self.sample_num]
                paths = paths[: self.sample_num]
            else:
                hits = hits[valid_idxs[: self.sample_num]]
                paths = paths[valid_idxs[: self.sample_num]]
        else:
            hits = hits[: self.sample_num]
            paths = paths[: self.sample_num]

        # Antithetic sampling: pair (M, gamma) with (~M, 1 - gamma)
        hits = torch.cat([hits, ~hits], dim=0)
        paths = torch.cat([paths, 1.0 - paths], dim=0)
        return hits, paths

    @staticmethod
    def _compute_mask_weights(masks: torch.Tensor, paths: torch.Tensor) -> torch.Tensor:
        masks_f = masks.to(torch.float32)
        gammas = paths.to(torch.float32)
        return (masks_f - gammas) / (gammas * (1.0 - gammas)).clamp_min(1e-6)

    @staticmethod
    def _get_path_control_variate(paths: torch.Tensor) -> torch.Tensor:
        """Experimental path-coordinate control variate h(gamma) = gamma - 0.5."""
        return paths.to(torch.float32).reshape(-1) - 0.5

    @staticmethod
    def _get_control_variate(masks: torch.Tensor) -> torch.Tensor:
        """Paper Eq. 9 count-based control variate with endpoint condition h(0)=h(p)=0."""
        p = float(masks.shape[-2] * masks.shape[-1])
        k = masks.to(torch.float32).sum(dim=(1, 2, 3))
        h = k / max(1.0, p) - 0.5
        h[(k == 0.0) | (k == p)] = 0.0
        return h

    @staticmethod
    def _estimate_beta(ys: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
        obs = torch.stack([ys.float(), hs.float()], dim=0)
        cov_mat = torch.cov(obs)
        cov, var_h = cov_mat[0, 1], cov_mat[1, 1]
        if float(var_h.abs().item()) < 1e-12:
            return torch.tensor(0.0, dtype=torch.float32)
        return cov / var_h

    def _get_baseline(self, x: torch.Tensor) -> torch.Tensor | float | int:
        if isinstance(self.baseline, str):
            kind = self.baseline.strip().lower()
            if kind == "blur":
                if self.blur_w <= 1:
                    return torch.zeros_like(x)
                return gaussian_blur_2d(x, self.blur_w, self.blur_s)
            if kind == "zero":
                return torch.zeros_like(x)
            if kind == "mean":
                return x.mean(dim=(-2, -1), keepdim=True).expand_as(x)
            raise ValueError(
                f"Unsupported GEFA string baseline '{self.baseline}'. "
                "Choose from 'blur', 'zero', 'mean', or pass a scalar/tuple/Tensor."
            )
        if isinstance(self.baseline, (int, float)):
            return float(self.baseline)
        if isinstance(self.baseline, torch.Tensor):
            return self.baseline
        if isinstance(self.baseline, tuple):
            return torch.tensor(self.baseline, dtype=x.dtype, device=x.device).reshape(
                1, len(self.baseline), 1, 1
            )
        raise ValueError(f"Unsupported GEFA baseline type: {type(self.baseline)!r}")
