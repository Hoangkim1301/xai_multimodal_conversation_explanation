"""Image explainer: GEFA, Integrated Gradients, Grad-CAM, occlusion, and LIME."""

import base64
import io
from typing import Any

import numpy as np

from src.xai.base import ExplainerBase


def project_heatmap_to_original(heatmap: np.ndarray, transform_info: dict[str, Any]) -> np.ndarray:
    """Remove letterbox padding and resize a model heatmap to source pixels."""
    original_size = transform_info.get("original_size") or {}
    resized_content_size = transform_info.get("resized_content_size") or {}
    padding = transform_info.get("padding") or {}

    original_width = int(original_size["width"])
    original_height = int(original_size["height"])
    model_input_size = transform_info.get("model_input_size") or {}
    model_width = int(model_input_size.get("width", 0))
    model_height = int(model_input_size.get("height", 0))
    content_width = int(resized_content_size["width"])
    content_height = int(resized_content_size["height"])
    left = int(padding.get("left", 0))
    top = int(padding.get("top", 0))

    values = np.asarray(heatmap, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Image heatmap must be a 2D array")
    if not model_width or not model_height:
        model_height, model_width = values.shape
    if values.shape != (model_height, model_width):
        from PIL import Image

        resized = Image.fromarray(
            (np.clip(values, 0.0, 1.0) * 255).round().astype(np.uint8), mode="L"
        ).resize((model_width, model_height), Image.Resampling.BILINEAR)
        values = np.asarray(resized, dtype=np.float32) / 255.0
    content = values[top : top + content_height, left : left + content_width]
    if content.shape != (content_height, content_width):
        raise ValueError("Image transform metadata does not match heatmap shape")

    from PIL import Image

    clipped = np.clip(content, 0.0, 1.0)
    image = Image.fromarray((clipped * 255).round().astype(np.uint8), mode="L")
    image = image.resize((original_width, original_height), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


class ImageExplainer(ExplainerBase):
    """Generates visual explanations for image classifiers.

    Supports Grad-CAM for eager PyTorch CNNs, occlusion sensitivity for
    black-box, TorchScript image classifiers and LIME when requested.
    """

    def explain(
        self,
        model: Any,
        instance: Any,
        target_class: int | None = None,
        layer_name: str | None = None,
        method: str = "auto",
        n_segments: int = 50,
        original_image: Any | None = None,
        transform_info: dict[str, Any] | None = None,
        **kwargs,
    ) -> dict:
        """Return local explanation for a single image instance.

        Args:
            model: PyTorch nn.Module with a forward method.
            instance: Preprocessed image tensor (1, C, H, W) or a
                      transformed tensor ready for model input.
            target_class: Index of the class to explain. If None,
                          uses the predicted class.
            layer_name: Name of the conv layer for Grad-CAM.
                        Defaults to the last conv layer.
            method: "auto", "gefa", "integrated_gradients" (alias "ig"),
                    "gradcam", "occlusion", or "lime".
            n_segments: Number of superpixels for LIME segmentation.

        Returns:
            Dict with keys: method, predicted_label, heatmap_b64,
            overlay_b64, top_regions, error (str|None).
        """
        raw_method = (method or "auto").strip().lower().replace("-", "_").replace(" ", "_")
        if raw_method in ("ig", "integrated_gradient", "integrated_gradients"):
            method_key = "integrated_gradients"
        elif raw_method == "grad_cam":
            method_key = "gradcam"
        else:
            method_key = raw_method

        try:
            if method_key == "lime":
                return self._lime_explain(
                    model,
                    instance,
                    target_class,
                    n_segments,
                    original_image,
                    transform_info,
                )

            if method_key == "integrated_gradients":
                return self._integrated_gradients_explain(
                    model,
                    instance,
                    target_class,
                    original_image=original_image,
                    transform_info=transform_info,
                    n_steps=kwargs.get("n_steps"),
                    baseline=kwargs.get("baseline"),
                    quadrature=kwargs.get("quadrature", "gauss_legendre"),
                    score_mode=kwargs.get("score_mode", "logit"),
                    contrast_class=kwargs.get("contrast_class"),
                    output_type=kwargs.get("output_type", "auto"),
                    n_noise_samples=int(kwargs.get("n_noise_samples", 1)),
                    noise_std=float(kwargs.get("noise_std", 0.1)),
                    display_sigma=float(kwargs.get("display_sigma", 2.0)),
                    percentile_clip=float(kwargs.get("percentile_clip", 99.0)),
                )

            if method_key in ("gefa", "auto"):
                result = self._gefa_explain(
                    model,
                    instance,
                    target_class,
                    original_image=original_image,
                    transform_info=transform_info,
                    sample_num=kwargs.get("sample_num"),
                    baseline=kwargs.get("baseline"),
                    quality_mode=kwargs.get("quality_mode"),
                    score_mode=kwargs.get("score_mode", "logit"),
                    contrast_class=kwargs.get("contrast_class"),
                    output_type=kwargs.get("output_type", "auto"),
                    control_variate=kwargs.get("control_variate", "paper_eq9"),
                    visual_enhanced=bool(kwargs.get("visual_enhanced", False)),
                )
                if "error" not in result:
                    return result
                if method_key == "gefa":
                    return result

            if method_key == "gradcam":
                return self._gradcam_explain(
                    model,
                    instance,
                    target_class,
                    layer_name,
                    original_image,
                    transform_info,
                )

            if method_key in ("occlusion", "auto"):
                result = self._occlusion_explain(
                    model,
                    instance,
                    target_class,
                    original_image=original_image,
                    transform_info=transform_info,
                )
                if "error" not in result:
                    return result
                if method_key == "occlusion":
                    return result

            return {
                "error": (
                    f"Could not generate explanation with method '{method}'. "
                    "Supported image attribution methods are 'gefa', 'integrated_gradients', "
                    "'occlusion', 'lime', and 'gradcam'."
                ),
                "method": method,
            }

        except Exception as exc:
            return {"error": f"Image explanation failed: {exc}", "method": method}

    def global_explain(
        self,
        model: Any,
        training_data: Any,
        layer_name: str | None = None,
        n_samples: int = 20,
        **kwargs,
    ) -> dict:
        """Return global explanation as the average heatmap over samples.

        Args:
            model: PyTorch nn.Module.
            training_data: Iterable of preprocessed image tensors.
            layer_name: Target conv layer for Grad-CAM.
            n_samples: Number of samples to average over.

        Returns:
            Dict with method, average_heatmap_b64, sample_count.
        """
        err = self._check_training_data(training_data)
        if err is not None:
            return err

        try:
            model.eval()
            accumulated = None
            count = 0
            requested_method = (
                str(kwargs.get("method") or "gefa")
                .strip()
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )
            use_ig = requested_method in ("ig", "integrated_gradient", "integrated_gradients")
            method = "integrated_gradients_global" if use_ig else "gefa_global"

            for i, batch in enumerate(training_data):
                if i >= n_samples:
                    break

                tensor = self._ensure_tensor(batch)
                if tensor is None:
                    continue

                try:
                    if use_ig:
                        result = self._compute_integrated_gradients_heatmap(
                            model,
                            tensor,
                            target_class=None,
                            n_steps=kwargs.get("n_steps"),
                            baseline=kwargs.get("baseline"),
                        )
                    else:
                        result = self._compute_gefa_heatmap(
                            model,
                            tensor,
                            target_class=None,
                            sample_num=kwargs.get("sample_num", 128),
                        )
                except Exception:
                    result = None
                if result is None or "error" in result:
                    result = self._compute_occlusion_heatmap(model, tensor)
                    method = "occlusion_global"
                if result is None or "error" in result:
                    continue

                heatmap = result["heatmap"]
                if accumulated is None:
                    accumulated = heatmap.astype(np.float64)
                else:
                    accumulated += heatmap
                count += 1

            if count == 0:
                return {"error": "No valid samples processed for global explanation."}

            avg_heatmap = (accumulated / count).astype(np.float32)
            return {
                "method": method,
                "average_heatmap_b64": self._heatmap_to_base64(avg_heatmap),
                "overlay_b64": self._overlay_to_base64(avg_heatmap),
                "sample_count": count,
            }

        except Exception as exc:
            return {"error": f"Global image explanation failed: {exc}"}

    def _integrated_gradients_explain(
        self,
        model: Any,
        instance: Any,
        target_class: int | None,
        original_image: Any | None = None,
        transform_info: dict[str, Any] | None = None,
        n_steps: int | None = None,
        baseline: Any = None,
        quadrature: str = "gauss_legendre",
        score_mode: str = "logit",
        contrast_class: int | None = None,
        output_type: str = "auto",
        n_noise_samples: int = 1,
        noise_std: float = 0.1,
        display_sigma: float = 2.0,
        percentile_clip: float = 99.0,
    ) -> dict:
        """Generate an Integrated Gradients attribution heatmap for one image."""
        result = self._compute_integrated_gradients_heatmap(
            model,
            instance,
            target_class=target_class,
            n_steps=n_steps,
            baseline=baseline,
            quadrature=quadrature,
            score_mode=score_mode,
            contrast_class=contrast_class,
            output_type=output_type,
            n_noise_samples=n_noise_samples,
            noise_std=noise_std,
            display_sigma=display_sigma,
            percentile_clip=percentile_clip,
        )
        if result is None or "error" in result:
            return result or {
                "error": "Integrated Gradients attribution failed.",
                "method": "integrated_gradients",
            }

        visual = self._build_visual_result(
            method="integrated_gradients",
            model=model,
            heatmap=result["heatmap"],
            predicted_class_index=result["predicted_class"],
            target_class_index=result["target_class"],
            original_image=original_image,
            transform_info=transform_info,
        )
        visual["n_steps"] = result["n_steps"]
        visual["quadrature"] = result["quadrature"]
        visual["baseline"] = result["baseline"]
        visual["score_mode"] = result["score_mode"]
        visual["convergence_delta"] = round(float(result["convergence_delta"]), 6)
        visual["relative_delta"] = round(float(result["relative_delta"]), 6)
        visual["target_score"] = round(float(result["target_score"]), 6)
        visual["baseline_score"] = round(float(result["baseline_score"]), 6)
        return visual

    def _compute_integrated_gradients_heatmap(
        self,
        model: Any,
        instance: Any,
        target_class: int | None = None,
        n_steps: int | None = None,
        baseline: Any = None,
        quadrature: str = "gauss_legendre",
        score_mode: str = "logit",
        contrast_class: int | None = None,
        output_type: str = "auto",
        n_noise_samples: int = 1,
        noise_std: float = 0.1,
        display_sigma: float = 2.0,
        percentile_clip: float = 99.0,
    ) -> dict | None:
        """Compute exact Integrated Gradients attribution and a display-ready heatmap."""
        try:
            from src.config.settings import settings
            from src.xai.integrated_gradients import (
                IntegratedGradients4Image,
                format_ig_display_heatmap,
            )

            tensor = self._ensure_tensor(instance)
            if tensor is None:
                return {"error": "Invalid image input — expected a tensor or array."}
            if tensor.shape[0] != 1:
                return {"error": "Integrated Gradients expects one image at a time."}

            used_steps = int(n_steps) if n_steps is not None else int(settings.ig_steps)
            used_baseline = baseline if baseline is not None else settings.ig_baseline

            explainer = IntegratedGradients4Image(
                n_steps=used_steps,
                baseline=used_baseline,
                quadrature=quadrature,
                n_noise_samples=n_noise_samples,
                noise_std=noise_std,
            )
            ig_res = explainer.explain(
                model,
                tensor,
                target_class=target_class,
                score_mode=score_mode,
                contrast_class=contrast_class,
                output_type=output_type,
                return_details=True,
            )
            heatmap = format_ig_display_heatmap(
                ig_res.spatial_attribution,
                positive_only=True,
                display_sigma=display_sigma,
                percentile_clip=percentile_clip,
            )
            return {
                "heatmap": heatmap,
                "raw_attribution": (
                    ig_res.spatial_attribution.squeeze(0).detach().cpu().numpy().astype(np.float32)
                ),
                "predicted_class": ig_res.predicted_class,
                "target_class": ig_res.target_class,
                "n_steps": ig_res.n_steps,
                "quadrature": ig_res.quadrature,
                "baseline": ig_res.baseline_kind,
                "score_mode": score_mode,
                "convergence_delta": ig_res.convergence_delta,
                "relative_delta": ig_res.relative_delta,
                "target_score": ig_res.target_score,
                "baseline_score": ig_res.baseline_score,
            }
        except ImportError:
            return {"error": "PyTorch is required for Integrated Gradients attribution."}
        except Exception as exc:
            return {
                "error": f"Integrated Gradients attribution failed: {exc}",
                "method": "integrated_gradients",
            }

    def _gefa_explain(
        self,
        model: Any,
        instance: Any,
        target_class: int | None,
        original_image: Any | None = None,
        transform_info: dict[str, Any] | None = None,
        sample_num: int | None = None,
        baseline: Any = None,
        quality_mode: str | None = None,
        score_mode: str = "logit",
        contrast_class: int | None = None,
        output_type: str = "auto",
        control_variate: str = "paper_eq9",
        visual_enhanced: bool = False,
    ) -> dict:
        """Generate a GEFA proxy-gradient attribution heatmap for one image."""
        result = self._compute_gefa_heatmap(
            model,
            instance,
            target_class=target_class,
            sample_num=sample_num,
            baseline=baseline,
            quality_mode=quality_mode,
            score_mode=score_mode,
            contrast_class=contrast_class,
            output_type=output_type,
            control_variate=control_variate,
            visual_enhanced=visual_enhanced,
        )
        if result is None or "error" in result:
            return result or {"error": "GEFA attribution failed.", "method": "gefa"}

        visual = self._build_visual_result(
            method="gefa",
            model=model,
            heatmap=result["heatmap"],
            predicted_class_index=result["predicted_class"],
            target_class_index=result["target_class"],
            original_image=original_image,
            transform_info=transform_info,
        )
        visual["sample_num"] = result["sample_num"]
        visual["score_mode"] = result["score_mode"]
        visual["control_variate"] = result["control_variate"]
        return visual

    def _compute_gefa_heatmap(
        self,
        model: Any,
        instance: Any,
        target_class: int | None = None,
        sample_num: int | None = None,
        baseline: Any = None,
        quality_mode: str | None = None,
        score_mode: str = "logit",
        contrast_class: int | None = None,
        output_type: str = "auto",
        control_variate: str = "paper_eq9",
        visual_enhanced: bool = False,
    ) -> dict | None:
        """Compute a GEFA attribution heatmap using black-box forward queries only."""
        try:
            import torch

            from src.config.settings import settings
            from src.xai.gefa import (
                GEFA4Image,
                extract_model_scores,
                get_model_device,
                get_model_dtype,
            )

            tensor = self._ensure_tensor(instance)
            if tensor is None:
                return {"error": "Invalid image input — expected a tensor or array."}
            if tensor.shape[0] != 1:
                return {"error": "GEFA expects one image at a time."}

            if hasattr(model, "eval"):
                model.eval()
            device = get_model_device(model, fallback=tensor.device)
            dtype = get_model_dtype(
                model, fallback=tensor.dtype if tensor.is_floating_point() else torch.float32
            )
            tensor = tensor.to(device=device, dtype=dtype)

            with torch.no_grad():
                output, resolved_type = extract_model_scores(model, tensor, output_type=output_type)
            if resolved_type == "labels":
                predicted_class = int(output[0].item())
                n_classes = None
            elif resolved_type == "binary_logit":
                predicted_class = 1 if float(output[0].item()) >= 0.0 else 0
                n_classes = 2
            else:
                if output.shape[0] != 1:
                    return {
                        "error": "Image model must return class scores shaped (batch, classes)."
                    }
                predicted_class = int(torch.argmax(output, dim=1).item())
                n_classes = output.shape[1]

            used_target = target_class if target_class is not None else predicted_class
            if n_classes is not None and (used_target < 0 or used_target >= n_classes):
                return {
                    "error": (
                        f"Invalid target_class={used_target} for image model with "
                        f"{n_classes} classes."
                    ),
                    "method": "gefa",
                }

            _, channels, height, width = tensor.shape
            budget = (
                int(sample_num)
                if sample_num is not None
                else (None if quality_mode is not None else int(settings.gefa_sample_num))
            )
            used_baseline = baseline if baseline is not None else settings.gefa_baseline

            gefa = GEFA4Image(
                sample_num=max(8, budget) if budget is not None else None,
                quality_mode=quality_mode,
                input_size=(channels, height, width),
                baseline=used_baseline,
                control_variate=control_variate,
            )
            if visual_enhanced:
                attr, enhanced = gefa.explain(
                    model,
                    tensor,
                    batch_size=64,
                    target_class=used_target,
                    visual_enhanced=True,
                    score_mode=score_mode,
                    contrast_class=contrast_class,
                    output_type=resolved_type,
                )
                chosen = enhanced if float(enhanced.abs().max()) > 1e-8 else attr
            else:
                attr = gefa.explain(
                    model,
                    tensor,
                    batch_size=64,
                    target_class=used_target,
                    visual_enhanced=False,
                    score_mode=score_mode,
                    contrast_class=contrast_class,
                    output_type=resolved_type,
                )
                chosen = attr

            # Positive proxy-gradient contributions supporting `used_target`.
            pos_attr = torch.relu(chosen)
            if float(pos_attr.max()) <= 1e-8:
                pos_attr = attr.abs()
            heatmap = pos_attr.squeeze(0).detach().cpu().numpy().astype(np.float32)
            return {
                "heatmap": self._normalize_heatmap(heatmap),
                "raw_attribution": attr.squeeze(0).detach().cpu().numpy().astype(np.float32),
                "predicted_class": predicted_class,
                "target_class": used_target,
                "sample_num": gefa.actual_sample_num,
                "score_mode": score_mode,
                "control_variate": control_variate,
            }
        except ImportError:
            return {"error": "PyTorch is required for GEFA attribution."}
        except Exception as exc:
            return {"error": f"GEFA attribution failed: {exc}"}

    def _gradcam_explain(
        self,
        model: Any,
        instance: Any,
        target_class: int | None,
        layer_name: str | None,
        original_image: Any | None = None,
        transform_info: dict[str, Any] | None = None,
    ) -> dict:
        """Generate a Grad-CAM heatmap for one image."""
        try:
            import torch  # noqa: F401 - verify optional dependency for Grad-CAM.

            tensor = self._ensure_tensor(instance)
            if tensor is None:
                return {"error": "Invalid image input — expected a tensor or array."}

            model.eval()
            result = self._compute_gradcam_heatmap(
                model, tensor, target_class=target_class, layer_name=layer_name
            )
            if result is None:
                return {"error": "Grad-CAM failed — check model and layer configuration."}

            heatmap = result["heatmap"]
            used_target = result["target_class"]
            pred_idx = result["predicted_class"]

            return self._build_visual_result(
                method="gradcam",
                model=model,
                heatmap=heatmap,
                predicted_class_index=pred_idx,
                target_class_index=used_target,
                original_image=original_image,
                transform_info=transform_info,
            )

        except ImportError:
            return {"error": "PyTorch is required for Grad-CAM."}
        except Exception as exc:
            return {"error": f"Grad-CAM failed: {exc}"}

    def _occlusion_explain(
        self,
        model: Any,
        instance: Any,
        target_class: int | None,
        patch_size: int = 4,
        stride: int = 2,
        original_image: Any | None = None,
        transform_info: dict[str, Any] | None = None,
    ) -> dict:
        """Explain an image by measuring score changes after patch masking.

        This requires only a callable model, so it remains available for
        TorchScript models where PyTorch module hooks (and therefore Grad-CAM)
        are not supported.
        """
        result = self._compute_occlusion_heatmap(
            model,
            instance,
            target_class=target_class,
            patch_size=patch_size,
            stride=stride,
        )
        if result is None or "error" in result:
            return result or {"error": "Occlusion sensitivity failed."}

        visual = self._build_visual_result(
            method="occlusion",
            model=model,
            heatmap=result["heatmap"],
            predicted_class_index=result["predicted_class"],
            target_class_index=result["target_class"],
            original_image=original_image,
            transform_info=transform_info,
        )
        visual["patch_size"] = patch_size
        visual["stride"] = stride
        return visual

    def _compute_occlusion_heatmap(
        self,
        model: Any,
        instance: Any,
        target_class: int | None = None,
        patch_size: int = 4,
        stride: int = 2,
    ) -> dict | None:
        """Compute an occlusion heatmap without requiring module hooks."""
        try:
            import torch

            tensor = self._ensure_tensor(instance)
            if tensor is None:
                return {"error": "Invalid image input — expected a tensor or array."}
            if tensor.shape[0] != 1:
                return {"error": "Occlusion sensitivity expects one image at a time."}

            model.eval()
            with torch.no_grad():
                output = model(tensor)
            if output.dim() != 2 or output.shape[0] != 1:
                return {"error": "Image model must return class scores shaped (batch, classes)."}

            predicted_class = int(torch.argmax(output, dim=1).item())
            used_target = target_class if target_class is not None else predicted_class
            if used_target < 0 or used_target >= output.shape[1]:
                used_target = predicted_class
            baseline_score = float(output[0, used_target].item())

            _, _, height, width = tensor.shape
            heatmap = np.zeros((height, width), dtype=np.float32)
            coverage = np.zeros((height, width), dtype=np.float32)
            masked_batches: list[Any] = []
            windows: list[tuple[int, int, int, int]] = []

            def process_masked_batch() -> None:
                if not masked_batches:
                    return

                batch = torch.cat(masked_batches, dim=0)
                with torch.no_grad():
                    masked_output = model(batch)
                score_drops = baseline_score - masked_output[:, used_target].detach().cpu().numpy()
                for score_drop, (top, bottom, left, right) in zip(
                    score_drops, windows, strict=False
                ):
                    heatmap[top:bottom, left:right] += max(float(score_drop), 0.0)
                    coverage[top:bottom, left:right] += 1
                masked_batches.clear()
                windows.clear()

            for top in range(0, height, stride):
                for left in range(0, width, stride):
                    bottom = min(top + patch_size, height)
                    right = min(left + patch_size, width)
                    masked = tensor.clone()
                    # Zero is a neutral baseline for normalized image tensors.
                    masked[:, :, top:bottom, left:right] = 0
                    masked_batches.append(masked)
                    windows.append((top, bottom, left, right))
                    if len(masked_batches) == 32:
                        process_masked_batch()
            process_masked_batch()

            heatmap = np.divide(heatmap, coverage, out=np.zeros_like(heatmap), where=coverage > 0)
            return {
                "heatmap": self._normalize_heatmap(heatmap),
                "predicted_class": predicted_class,
                "target_class": used_target,
            }
        except ImportError:
            return {"error": "PyTorch is required for occlusion sensitivity."}
        except Exception as exc:
            return {"error": f"Occlusion sensitivity failed: {exc}"}

    def _compute_gradcam_heatmap(
        self,
        model: Any,
        tensor: Any,
        target_class: int | None,
        layer_name: str | None,
    ) -> dict | None:
        """Run the Grad-CAM computation and return heatmap + class info."""
        import torch

        target_layer = self._resolve_target_layer(model, layer_name)
        if target_layer is None:
            return None

        activations = []
        gradients = []

        def forward_hook(_module, _inputs, output):
            activations.append(output.detach())

        def backward_hook(_module, _grad_input, grad_output):
            if grad_output[0] is not None:
                gradients.append(grad_output[0].detach())

        fwd_handle = target_layer.register_forward_hook(forward_hook)
        bwd_handle = target_layer.register_full_backward_hook(backward_hook)

        try:
            output = model(tensor)
            if output.dim() == 1:
                output = output.unsqueeze(0)
            elif output.dim() > 2:
                return None

            pred_idx = int(torch.argmax(output, dim=1).item())
            used_target = target_class if target_class is not None else pred_idx
            if used_target < 0 or used_target >= output.shape[1]:
                used_target = pred_idx

            score = output[0, used_target]
            model.zero_grad()
            score.backward(retain_graph=False)

            if not activations or not gradients:
                return None

            act = activations[0]
            grad = gradients[0]

            if grad.dim() == 4:
                weights = grad.mean(dim=(2, 3), keepdim=True)
            elif grad.dim() == 3:
                weights = grad.mean(dim=1, keepdim=True).transpose(-1, -2).unsqueeze(-1)
            else:
                return None

            cam = (weights * act).sum(dim=1, keepdim=True)
            cam = torch.relu(cam)

            cam = cam.squeeze().cpu().numpy()
            if cam.size == 0:
                return None

            cam = self._normalize_heatmap(cam)

            return {
                "heatmap": cam,
                "predicted_class": pred_idx,
                "target_class": used_target,
            }

        finally:
            fwd_handle.remove()
            bwd_handle.remove()

    def _resolve_target_layer(self, model: Any, layer_name: str | None) -> Any:
        """Locate the target conv layer for Grad-CAM."""
        if layer_name is not None:
            for name, module in model.named_modules():
                if name == layer_name:
                    return module
            return None

        last_conv = None
        for module in model.modules():
            import torch.nn as nn

            if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                last_conv = module

        return last_conv

    def _lime_explain(
        self,
        model: Any,
        instance: Any,
        target_class: int | None,
        n_segments: int,
        original_image: Any | None = None,
        transform_info: dict[str, Any] | None = None,
    ) -> dict:
        """LIME for image: superpixel perturbation explanation."""
        try:
            from lime import lime_image
            from skimage.segmentation import slic

            image = self._tensor_to_numpy(instance)
            if image is None:
                return {"error": "Could not convert input to numpy image array."}

            segments = slic(image, n_segments=n_segments, compactness=10, start_label=1)
            n_segments_actual = int(segments.max()) + 1

            predict_fn = self._build_predict_fn(model)
            if predict_fn is None:
                return {"error": "LIME requires a callable model with numpy I/O."}

            explainer = lime_image.LimeImageExplainer()
            explanation = explainer.explain_instance(
                image,
                predict_fn,
                top_labels=min(5, n_segments_actual),
                hide_color=0,
                num_samples=50,
                segmentation_fn=lambda x: slic(
                    x, n_segments=n_segments, compactness=10, start_label=1
                ),
            )

            if target_class is None:
                try:
                    top_label = explanation.top_labels[0]
                except IndexError:
                    return {"error": "LIME could not identify a top label."}
            else:
                top_label = target_class

            try:
                temp, mask = explanation.get_image_and_mask(
                    top_label, positive_only=True, num_features=5, hide_rest=False
                )
            except Exception:
                return {"error": "LIME returned no image mask."}

            heatmap = self._mask_to_heatmap(mask, segments, n_segments_actual)

            result = self._build_visual_result(
                method="lime",
                model=model,
                heatmap=heatmap,
                predicted_class_index=top_label,
                original_image=original_image,
                transform_info=transform_info,
            )
            result["n_segments"] = int(n_segments_actual)
            return result

        except ImportError as exc:
            return {
                "error": f"LIME image requires scikit-image and lime: {exc}",
                "method": "lime",
            }
        except Exception as exc:
            return {"error": f"LIME image failed: {exc}", "method": "lime"}

    def _ensure_tensor(self, instance: Any) -> Any:
        """Convert a numpy array, PIL image, or pre-built tensor to a 4D tensor."""
        try:
            import torch
        except ImportError:
            return None

        if isinstance(instance, torch.Tensor):
            tensor = instance
        elif isinstance(instance, np.ndarray):
            tensor = torch.from_numpy(instance).float()
        else:
            try:
                from PIL import Image

                if isinstance(instance, Image.Image):
                    arr = np.array(instance).astype(np.float32) / 255.0
                    if arr.ndim == 3:
                        arr = arr.transpose(2, 0, 1)
                    tensor = torch.from_numpy(arr).float().unsqueeze(0)
                else:
                    return None
            except ImportError:
                return None

        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 4:
            return None

        return tensor

    def _tensor_to_numpy(self, tensor: Any) -> np.ndarray | None:
        """Convert a tensor to a displayable HWC numpy image."""
        display_image = False
        if isinstance(tensor, np.ndarray):
            arr = tensor
        else:
            try:
                from PIL import Image

                if isinstance(tensor, Image.Image):
                    arr = np.asarray(tensor.convert("RGB"))
                    display_image = True
                else:
                    import torch

                    if isinstance(tensor, torch.Tensor):
                        arr = tensor.detach().cpu().numpy()
                    else:
                        return None
            except ImportError:
                return None

        if arr.ndim == 4:
            arr = arr[0]
        if not display_image and arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
            arr = arr.transpose(1, 2, 0)

            arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)

        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.shape[-1] == 4:
            arr = arr[..., :3]

        return arr

    def _build_predict_fn(self, model: Any):
        """Wrap a model into a numpy-in / numpy-out predict function for LIME."""
        try:
            import torch

            if isinstance(model, torch.nn.Module):
                model.eval()

                def predict_fn(images: np.ndarray) -> np.ndarray:
                    batch = (
                        torch.from_numpy(images.transpose(0, 3, 1, 2)).contiguous().float() / 255.0
                    )
                    with torch.no_grad():
                        output = model(batch)
                    if hasattr(output, "numpy"):
                        output = output.numpy()
                    return output

                return predict_fn
        except ImportError:
            pass

        if callable(model):
            return model

        return None

    def _format_label(self, model: Any, class_index: int) -> str:
        """Resolve a class index into a human-readable label string."""
        classes = getattr(model, "classes_", None)
        if classes is not None and 0 <= int(class_index) < len(classes):
            return str(classes[int(class_index)])
        return f"class_{int(class_index)}"

    def _build_visual_result(
        self,
        method: str,
        model: Any,
        heatmap: np.ndarray,
        predicted_class_index: int,
        target_class_index: int | None = None,
        original_image: Any | None = None,
        transform_info: dict[str, Any] | None = None,
    ) -> dict:
        """Build the shared response payload for image explanation methods."""
        result = {
            "method": method,
            "predicted_label": self._format_label(model, predicted_class_index),
            "predicted_class_index": int(predicted_class_index),
            "target_class_index": (
                int(target_class_index) if target_class_index is not None else None
            ),
            "heatmap_b64": self._heatmap_to_base64(heatmap),
            "overlay_b64": self._overlay_to_base64(heatmap),
            "top_regions": self._extract_top_regions(heatmap, n=5),
        }
        if original_image is not None and transform_info is not None:
            projected = project_heatmap_to_original(heatmap, transform_info)
            result["original_heatmap_b64"] = self._heatmap_to_base64(projected)
            result["original_overlay_b64"] = self._overlay_on_image_to_base64(
                original_image, projected
            )
            result["visualization_space"] = "original"
        else:
            result["visualization_space"] = "model_input"
        return result

    def _normalize_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """Normalize a 2D heatmap to the [0, 1] range."""
        heatmap = heatmap - heatmap.min()
        max_val = heatmap.max()
        if max_val > 0:
            heatmap = heatmap / max_val
        return heatmap.astype(np.float32)

    def _heatmap_to_base64(self, heatmap: np.ndarray) -> str:
        """Encode a heatmap as a base64 PNG."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return self._fallback_heatmap_b64(heatmap)

        cmap = plt.get_cmap("jet")
        colored = cmap(heatmap)[..., :3]
        fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
        ax.imshow(colored)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _overlay_to_base64(self, heatmap: np.ndarray) -> str:
        """Encode a jet heatmap as a base64 PNG string."""
        return self._heatmap_to_base64(heatmap)

    def _overlay_on_image_to_base64(self, original_image: Any, heatmap: np.ndarray) -> str:
        """Encode a heatmap blended with the original RGB image."""
        image = self._tensor_to_numpy(original_image)
        if image is None or image.shape[:2] != heatmap.shape:
            return self._heatmap_to_base64(heatmap)

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return self._heatmap_to_base64(heatmap)

        colored = plt.get_cmap("jet")(heatmap)[..., :3]
        base = image.astype(np.float32) / 255.0
        blended = np.clip(0.55 * base + 0.45 * colored, 0.0, 1.0)
        fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
        ax.imshow(blended)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _fallback_heatmap_b64(self, heatmap: np.ndarray) -> str:
        """Encode a heatmap as base64 PNG without matplotlib."""
        try:
            from PIL import Image
        except ImportError:
            return ""

        uint8 = (heatmap * 255).astype(np.uint8)
        rgb = np.stack([uint8, uint8, uint8], axis=-1)
        img = Image.fromarray(rgb, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _mask_to_heatmap(
        self, mask: np.ndarray, segments: np.ndarray, n_segments: int
    ) -> np.ndarray:
        """Expand an LIME superpixel mask into a full-size heatmap."""
        if mask.ndim == 2 and mask.shape == segments.shape:
            heatmap = np.abs(mask).astype(np.float32)
            return self._normalize_heatmap(heatmap)

        heatmap = np.zeros(segments.shape, dtype=np.float32)
        for seg_id in range(n_segments):
            weight = float(mask[seg_id]) if seg_id < len(mask) else 0.0
            if weight <= 0:
                continue
            heatmap[segments == seg_id] = weight
        return self._normalize_heatmap(heatmap)

    def _extract_top_regions(self, heatmap: np.ndarray, n: int = 5) -> list[dict]:
        """Return the top-N hot regions in a heatmap."""
        flat = heatmap.flatten()
        if flat.size == 0:
            return []

        threshold = float(np.percentile(flat, 90))
        binary = heatmap >= threshold

        labeled = self._simple_connected_components(binary)
        regions = []

        for region_id in range(1, labeled.max() + 1):
            ys, xs = np.where(labeled == region_id)
            if len(ys) == 0:
                continue
            regions.append(
                {
                    "centroid_y": int(round(float(ys.mean()))),
                    "centroid_x": int(round(float(xs.mean()))),
                    "area": int(len(ys)),
                    "mean_intensity": round(float(heatmap[ys, xs].mean()), 4),
                }
            )

        regions.sort(key=lambda r: r["mean_intensity"], reverse=True)
        return regions[:n]

    def _simple_connected_components(self, binary: np.ndarray) -> np.ndarray:
        """Lightweight connected-component labelling (4-connectivity)."""
        h, w = binary.shape
        labels = np.zeros_like(binary, dtype=np.int32)
        next_label = 0

        for y in range(h):
            for x in range(w):
                if not binary[y, x] or labels[y, x] != 0:
                    continue
                next_label += 1
                stack = [(y, x)]
                while stack:
                    cy, cx = stack.pop()
                    if not (0 <= cy < h and 0 <= cx < w):
                        continue
                    if not binary[cy, cx] or labels[cy, cx] != 0:
                        continue
                    labels[cy, cx] = next_label
                    stack.extend([(cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)])

        return labels
