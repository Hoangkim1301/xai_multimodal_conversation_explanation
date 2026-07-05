import numpy as np
from PIL import Image
from typing import Callable, Optional, Tuple
import torch.nn as nn
import torch.nn.functional as F


# Compatibility class for models saved via torch.save(model, ...)
# from test_mnist_pipeline.py where the class path is __main__.MnistCNN.
class MnistCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 56 * 56, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

class ModelIngestor:
    """Detects the uploaded file type and loads it into a usable object.
    Tries to always end up with a live PyTorch nn.Module when possible,
    """

    def __init__(self, file_path: str, framework_hint: Optional[str] = None):
        self.file_path = file_path
        self.framework_hint = framework_hint
        self.model = None
        self.framework = None  # "torch" | "tf" | "onnx" | "sklearn"

    def load(self):
        ext = self.file_path.split(".")[-1].lower()

        if ext in ("pt", "pth"):
            self._load_torch()
        elif ext in ("h5", "keras") or "saved_model" in self.file_path:
            self._load_tf()
        elif ext == "onnx":
            self._load_onnx()
        elif ext in ("pkl", "joblib"):
            self._load_sklearn()
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        return self.model, self.framework

    def _load_torch(self):
        import torch
        try:
            obj = torch.load(self.file_path, map_location="cpu", weights_only=False)
        except TypeError:
            # older torch versions without weights_only kwarg
            obj = torch.load(self.file_path, map_location="cpu")
        if isinstance(obj, torch.nn.Module):
            obj.eval()
            self.model = obj
            self.framework = "torch"
        else:
            # state_dict only -> cannot reconstruct architecture blindly
            raise ValueError(
                "Uploaded file is a state_dict only. Please upload a full "
                "model (torch.save(model, path)) or provide the model class."
            )

    def _load_tf(self):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(self.file_path)
        self.framework = "tf"

    def _load_onnx(self):
        import onnxruntime as ort
        try:
            # Attempt conversion to live PyTorch to unlock gradient methods
            import onnx
            from onnx2torch import convert
            onnx_model = onnx.load(self.file_path)
            torch_model = convert(onnx_model)
            torch_model.eval()
            self.model = torch_model
            self.framework = "torch"
        except Exception:
            # Fallback: keep as pure black-box ONNX runtime session
            self.model = ort.InferenceSession(self.file_path)
            self.framework = "onnx"

    def _load_sklearn(self):
        import joblib
        self.model = joblib.load(self.file_path)
        self.framework = "sklearn"


# -----------------------------------------------------------------------
# STAGE 2: UNIFIED PREDICT WRAPPER
# -----------------------------------------------------------------------

class UnifiedPredictor:
    """Wraps any loaded model into a single predict_fn(images) -> probs interface.
    images: np.ndarray of shape (N, H, W, C), values in [0, 255] or [0, 1]
    """

    def __init__(self, model, framework: str, input_size: Tuple[int, int] = (224, 224)):
        self.model = model
        self.framework = framework
        self.input_size = input_size

    def predict_fn(self, images: np.ndarray) -> np.ndarray:
        if self.framework == "torch":
            return self._predict_torch(images)
        elif self.framework == "tf":
            return self._predict_tf(images)
        elif self.framework == "onnx":
            return self._predict_onnx(images)
        elif self.framework == "sklearn":
            return self._predict_sklearn(images)
        else:
            raise ValueError(f"Unknown framework: {self.framework}")

    def _preprocess_torch(self, images: np.ndarray):
        import torch
        x = images.astype(np.float32)
        if x.max() > 1.5:
            x = x / 255.0
        x = np.transpose(x, (0, 3, 1, 2))  # NHWC -> NCHW
        return torch.tensor(x, dtype=torch.float32)

    def _predict_torch(self, images: np.ndarray) -> np.ndarray:
        import torch
        x = self._preprocess_torch(images)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1)
        return probs.cpu().numpy()

    def _predict_tf(self, images: np.ndarray) -> np.ndarray:
        x = images.astype(np.float32)
        if x.max() > 1.5:
            x = x / 255.0
        logits = self.model.predict(x, verbose=0)
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    def _predict_onnx(self, images: np.ndarray) -> np.ndarray:
        x = images.astype(np.float32)
        if x.max() > 1.5:
            x = x / 255.0
        x = np.transpose(x, (0, 3, 1, 2))
        input_name = self.model.get_inputs()[0].name
        outputs = self.model.run(None, {input_name: x})
        logits = outputs[0]
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    def _predict_sklearn(self, images: np.ndarray) -> np.ndarray:
        n = images.shape[0]
        flat = images.reshape(n, -1)
        return self.model.predict_proba(flat)
def render_attribution_overlay(explanations, save_path: str = "output/attribution_overlay.png"):

    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    result = explanations.plot(index=0)

    if isinstance(result, (list, tuple)):
        figs = [f for f in result if isinstance(f, Figure)]
        fig = figs[0] if figs else plt.gcf()
    elif isinstance(result, Figure):
        fig = result
    else:
        # plot() may have drawn on the current figure without returning one
        fig = plt.gcf()
    #check if folder exists
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return save_path


# -----------------------------------------------------------------------
# STAGE 3: FEATURE ATTRIBUTION (HEATMAP OVERLAY)
# -----------------------------------------------------------------------

class FeatureAttributionExplainer:
    """Produces an image with highlighted important regions.
    Uses OmniXAI's vision explainers: Grad-CAM for white-box (torch/tf),
    LIME for black-box (onnx/sklearn).
    """

    def __init__(self, predictor: UnifiedPredictor):
        self.predictor = predictor

    def explain(self, image: np.ndarray, target_class: Optional[int] = None):
        from omnixai.data.image import Image as OmniImage

        omni_img = OmniImage(image, batched=False)

        if self.predictor.framework in ("torch", "tf"):
            return self._gradcam_explain(omni_img, target_class)
        else:
            return self._lime_explain(omni_img, target_class)

    def _gradcam_explain(self, omni_img, target_class):
        from omnixai.explainers.vision import GradCAM

        # IMPORTANT: preprocess_function must return the TENSOR fed into the
        # model (for gradient computation), NOT the final prediction
        # probabilities. GradCAM calls self.model(inputs) internally using
        # whatever this function returns, so passing predict_fn here breaks
        # things (it returns a [N, num_classes] tensor, not an image tensor).
        if self.predictor.framework == "torch":
            preprocess_fn = lambda ims: self.predictor._preprocess_torch(ims.to_numpy())
        else:
            preprocess_fn = lambda ims: ims.to_numpy()

        explainer = GradCAM(
            model=self.predictor.model,
            target_layer=self._find_target_layer(),
            preprocess_function=preprocess_fn,
        )
        explanations = explainer.explain(omni_img, y=target_class)
        return explanations  # .ipython_plot() or .get_explanations() for overlay image

    def _lime_explain(self, omni_img, target_class):
        from omnixai.explainers.vision import LimeImage

        # LIME correctly expects predict_function to return probabilities,
        # since it is fully black-box (perturbs input, checks output).
        explainer = LimeImage(
            predict_function=lambda ims: self.predictor.predict_fn(ims.to_numpy())
        )
        explanations = explainer.explain(omni_img, y=target_class)
        return explanations

    def _find_target_layer(self):
        if self.predictor.framework == "torch":
            import torch.nn as nn
            model = self.predictor.model
            conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
            if not conv_layers:
                raise ValueError("No Conv2d layer found for Grad-CAM.")
            return conv_layers[-1]
        return None  # TF: pass layer name string if needed
    
def feature_important(
    model_file_path: str,
    image_path: str,
    target_class: Optional[int] = None,
    # counterfactual_target_class: Optional[int] = None,
):
    """ upload -> ingest -> wrap -> explain -> render."""

    # Stage 1
    ingestor = ModelIngestor(model_file_path)
    model, framework = ingestor.load()

    # Stage 2
    predictor = UnifiedPredictor(model, framework)

    # Load and prep image
    image = np.array(Image.open(image_path).convert("RGB").resize((224, 224)))

    # Stage 3: feature attribution
    attribution_explainer = FeatureAttributionExplainer(predictor)
    attribution_result = attribution_explainer.explain(image, target_class=target_class)
    attribution_path = render_attribution_overlay(attribution_result)

    

    return attribution_path


if __name__ == "__main__":
    results = feature_important(
        model_file_path="backend/tests/xai/image_sample/mnist_full_model.pt",
        image_path="backend/tests/xai/image_sample/mnist_sample.png",
        target_class=None,
        # counterfactual_target_class=1,
    )
    print(results)