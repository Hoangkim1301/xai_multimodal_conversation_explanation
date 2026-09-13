import numpy as np
from PIL import Image

from src.xai.image import ImageExplainer


def test_tensor_to_numpy_accepts_pil_original_images() -> None:
    image = Image.new("RGB", (5, 3), color=(255, 0, 0))

    result = ImageExplainer()._tensor_to_numpy(image)

    assert result is not None
    assert result.shape == (3, 5, 3)
    assert result.dtype == np.uint8
