"""Image explainer: Grad-CAM, occlusion sensitivity, and LIME for classifiers."""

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
            method: "auto", "gradcam", "occlusion", or "lime".
            n_segments: Number of superpixels for LIME segmentation.

        Returns:
            Dict with keys: method, predicted_label, heatmap_b64,
            overlay_b64, top_regions, error (str|None).
        """
        try:
            if method == "lime":
                return self._lime_explain(
                    model,
                    instance,
                    target_class,
                    n_segments,
                    original_image,
                    transform_info,
                )

            if method in ("gradcam", "auto"):
                result = self._gradcam_explain(
                    model,
                    instance,
                    target_class,
                    layer_name,
                    original_image,
                    transform_info,
                )
                if "error" not in result:
                    return result
                if method == "gradcam":
                    return result

            if method in ("occlusion", "auto"):
                result = self._occlusion_explain(
                    model,
                    instance,
                    target_class,
                    original_image=original_image,
                    transform_info=transform_info,
                )
                if "error" not in result:
                    return result
                if method == "occlusion":
                    return result

            return {
                "error": (
                    f"Could not generate explanation with method '{method}'. "
                    "Grad-CAM needs an eager PyTorch CNN; occlusion sensitivity "
                    "needs a callable image model."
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
            method = "gradcam_global"

            for i, batch in enumerate(training_data):
                if i >= n_samples:
                    break

                tensor = self._ensure_tensor(batch)
                if tensor is None:
                    continue

                try:
                    result = self._compute_gradcam_heatmap(
                        model, tensor, target_class=None, layer_name=layer_name
                    )
                except Exception:
                    result = None
                if result is None:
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
