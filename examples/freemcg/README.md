# FreeMCG image counterfactuals

Generate an image for a requested target class using the diffusion sampler from
[FreeMCG](https://github.com/one-june/FreeMCG). This branch runner accepts a
SIMXAI RGB TorchScript classifier with embedded `classes_` and
`image_preprocessing` metadata. The examples use the project's converted
[bebird Cats vs Dogs EfficientNet-B0](https://huggingface.co/bebird/cats-vs-dogs-efficientnet-b0).

## Example results

![Input photos and FreeMCG candidates](results/comparison.png)

| Input and target | Target score on input | Target score on candidate | Runtime on RTX 3090 |
|---|---:|---:|---:|
| Cat → Dog | <0.001% | 62.64% | 41.77 s |
| Dog → Cat | 2.06% | 96.80% | 41.30 s |

Both saved candidates changed the classifier's top class with the default
settings and seed 0. The visible texture artifacts limit how much these
examples say about natural changes in the animal's appearance. Timings cover
sampling, saving the PNG, and checking its prediction; model loading is extra.

## Run

Use Python 3.10+, PyTorch 2.6+ with CUDA, Pillow, and NumPy. CPU execution is
available with `--device cpu`. Clone the upstream U-Net code and download
OpenAI's 256-pixel unconditional ImageNet checkpoint (2.21 GB).

```sh
git clone https://github.com/one-june/FreeMCG.git /tmp/FreeMCG
git -C /tmp/FreeMCG checkout 983dc609745321a31945d7ed389d93aa9b95a274
curl -fL -o /tmp/256x256_diffusion_uncond.pt \
  https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt
echo 'fd9dd2335b8736d521de0aed54bd90ca  /tmp/256x256_diffusion_uncond.pt' | md5sum -c -
```

From the SIMXAI repository root, supply the trained TorchScript classifier and a
photo. The output directory must be new. In this workspace the classifier is
in `../models/cats-vs-dogs-efficientnet-b0/`.

```sh
PYTHONPATH=/tmp/FreeMCG python examples/freemcg/run.py \
  --classifier ../models/cats-vs-dogs-efficientnet-b0/cats-vs-dogs-efficientnet-b0-scripted.pt \
  --diffusion /tmp/256x256_diffusion_uncond.pt \
  --image examples/freemcg/results/cat-to-dog/input.png \
  --target Dog --output /tmp/cat-to-dog
```

To run the reverse example, use `results/dog-to-cat/input.png` from this
directory and set `--target Cat`. Use the parameters in each example's
`results.json` to reproduce that run. Lower `--batch-size` to reduce GPU
memory use without changing the number of particles.

<details>
<summary>Prepare the example classifier on a fresh checkout</summary>

With a matching torchvision installation and `huggingface_hub`, run this from
the repository root to rebuild the TorchScript classifier used by the commands above.

```python
from pathlib import Path
from typing import Any, Dict, List

import torch
from huggingface_hub import hf_hub_download
from torchvision.models import efficientnet_b0

weights = hf_hub_download("bebird/cats-vs-dogs-efficientnet-b0", "best_model.pt",
                          revision="a698ad376ce63a9e345f62d1dc47e381005045c3")
model = efficientnet_b0(weights=None, num_classes=2).eval()
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
model.classes_ = torch.jit.Attribute(["Cat", "Dog"], List[str])
model.image_preprocessing = torch.jit.Attribute({
    "size": [224, 224], "color_mode": "rgb", "resize_mode": "letterbox", "pad_value": 0.,
    "normalize_mean": [0.485, 0.456, 0.406], "normalize_std": [0.229, 0.224, 0.225],
}, Dict[str, Any])
directory = Path("../models/cats-vs-dogs-efficientnet-b0")
directory.mkdir(parents=True, exist_ok=True)
torch.jit.script(model).save(str(directory / "cats-vs-dogs-efficientnet-b0-scripted.pt"))
```

</details>

## How to read the results

`input.png` is the RGB source framed on the 256-pixel diffusion canvas.
`candidate.png` is the mean of the final denoised particles. The runner reloads
both PNGs, resizes them to the classifier's declared input size, applies its
normalization, and records both class probabilities in `results.json`.
`flipped_to_target` requires the original prediction to differ from the target
and the saved candidate to be classified as the target.

The implementation follows the [upstream particle update](https://github.com/one-june/FreeMCG/blob/983dc609745321a31945d7ed389d93aa9b95a274/freemcg.py):
denoise noisy particles, center the class logits and particle images, weight
each particle by the target-class residual, and add that direction and an L1
proximity term to the reverse diffusion step. It queries the classifier for
logits without requesting classifier gradients. This adaptation preserves a
fixed RGB intensity scale, letterboxes the input, and uses a timestep schedule
that starts at the actual noise level and ends at the clean estimate.
The default demo budget is 16 particles and 32 denoising steps. The upstream
ImageNet example uses 100 particles and 100 steps.

The cat photo is Chelsea from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea).
The dog photo is the [PyTorch Hub sample](https://github.com/pytorch/hub/blob/master/images/dog.jpg).
