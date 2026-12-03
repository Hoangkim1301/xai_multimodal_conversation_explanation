"""Generate a FreeMCG image counterfactual for a SIMXAI RGB TorchScript classifier."""

import argparse
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F


def load_denoiser(checkpoint, device):
    # Set PYTHONPATH to the pinned FreeMCG checkout (see README).
    from blended_diffusion_custom.guided_diffusion.guided_diffusion.unet import (
        UNetModel,
    )

    model = UNetModel(
        image_size=256,
        in_channels=3,
        model_channels=256,
        out_channels=6,
        num_res_blocks=2,
        channel_mult=(1, 1, 2, 2, 4, 4),
        attention_resolutions=(8, 16, 32),
        num_heads=4,
        num_head_channels=64,
        resblock_updown=True,
        use_scale_shift_norm=True,
        use_fp16=device.type == "cuda",
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval().to(device)
    if device.type == "cuda":
        model.convert_to_fp16()
    betas = np.linspace(0.0001, 0.02, 1000, dtype=np.float64)
    alphas = torch.tensor(np.cumprod(1 - betas), dtype=torch.float32, device=device)
    return model, alphas


def match_norm(direction, noise):
    length = direction.flatten(1).norm(dim=1)
    scale = noise.flatten(1).norm(dim=1) / length.clamp_min(1e-12)
    return direction * scale[:, None, None, None]


def generate(original, logits_fn, denoiser, alphas, target, args):
    device = original.device
    generator = torch.Generator(device=device).manual_seed(args.seed)

    def noise_like(batch):
        return torch.randn(batch.shape, generator=generator, device=device)

    start = round((len(alphas) - 1) * args.strength)
    if not 2 <= args.steps <= start + 1:
        raise ValueError(f"steps must be between 2 and {start + 1} for this strength")
    times = np.linspace(start, 0, args.steps).round().astype(int).tolist()
    ensemble = original.expand(args.particles, -1, -1, -1)
    x = alphas[start].sqrt() * ensemble + (1 - alphas[start]).sqrt() * noise_like(
        ensemble
    )
    for i, t in enumerate(times):
        noise_batches = []
        for batch in x.split(args.batch_size):
            ts = torch.full((len(batch),), t, device=device, dtype=torch.long)
            # The second half of the network output describes learned variance.
            noise_batches.append(denoiser(batch, ts)[:, :3].float())
        noise = torch.cat(noise_batches)
        a = alphas[t]
        clean = ((x - (1 - a).sqrt() * noise) / a.sqrt()).clamp(-1, 1)
        if i == len(times) - 1:
            return clean.mean(dim=0, keepdim=True)

        logits = logits_fn(clean)
        residual = -logits.softmax(dim=1)
        residual[:, target] += 1
        weights = ((logits - logits.mean(dim=0)) * residual).sum(dim=1)
        direction = (clean - clean.mean(dim=0)) * weights[:, None, None, None]
        guidance = args.guidance * match_norm(direction, noise)
        guidance -= args.proximity * match_norm((clean - original).sign(), noise)
        a_next = alphas[times[i + 1]]
        sigma = (
            args.eta * ((1 - a / a_next) * (1 - a_next) / (1 - a)).clamp_min(0).sqrt()
        )
        x = (
            a_next.sqrt() * clean
            + sigma * noise_like(x)
            + (1 - a_next - sigma.square()).clamp_min(0).sqrt() * noise
            + (a * a_next).sqrt() * guidance
        )
    raise RuntimeError("Empty diffusion schedule")


def to_tensor(image, device):
    rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0)
    return rgb.to(device=device, dtype=torch.float32) / 127.5 - 1


@torch.inference_mode()
def run(args, output):
    device = torch.device(args.device)
    classifier = torch.jit.load(str(args.classifier), map_location=device).eval()
    labels = list(classifier.classes_)
    if args.target not in labels:
        raise ValueError(f"Choose a target from {labels}")
    contract = classifier.image_preprocessing
    if (
        contract.get("color_mode") != "rgb"
        or contract.get("resize_mode") != "letterbox"
    ):
        raise ValueError("Expected a SIMXAI RGB letterbox classifier")
    height, width = contract["size"]
    if height != width:
        raise ValueError("This runner supports square classifier inputs")
    mean = contract.get("normalize_mean") or [0.0, 0.0, 0.0]
    std = contract.get("normalize_std") or [1.0, 1.0, 1.0]
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def logits_fn(batch):
        rgb = ((batch.clamp(-1, 1) + 1) * 127.5).round() / 255.0
        rgb = F.interpolate(
            rgb, (height, width), mode="bilinear", align_corners=False, antialias=True
        )
        return classifier(((rgb * 255).round() / 255.0 - mean) / std)

    def score_png(path):
        # Verify the saved artifact using PIL resizing, as in the SIMXAI image loader.
        with Image.open(path) as image:
            resized = image.convert("RGB").resize(
                (width, height), Image.Resampling.BILINEAR
            )
            rgb = (
                torch.from_numpy(np.array(resized)).permute(2, 0, 1).to(device) / 255.0
            )
        scores = classifier((rgb.unsqueeze(0) - mean) / std).softmax(1)[0].tolist()
        return dict(zip(labels, scores, strict=True))

    denoiser, alphas = load_denoiser(args.diffusion, device)
    with Image.open(args.image) as image:
        pad = round(255 * contract.get("pad_value", 0.0))
        canvas = ImageOps.pad(
            ImageOps.exif_transpose(image).convert("RGB"),
            (256, 256),
            method=Image.Resampling.BILINEAR,
            color=(pad, pad, pad),
        )
    source = output / "input.png"
    candidate = output / "candidate.png"
    canvas.save(source)
    before = score_png(source)
    start = time.monotonic()
    result = generate(
        to_tensor(canvas, device),
        logits_fn,
        denoiser,
        alphas,
        labels.index(args.target),
        args,
    )
    if not torch.isfinite(result).all():
        raise RuntimeError("Denoising produced a non-finite image")
    pixels = ((result[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0)
    Image.fromarray(pixels.cpu().numpy()).save(candidate)
    after = score_png(candidate)
    report = {
        "input": args.image.name,
        "classifier": args.classifier.name,
        "diffusion_checkpoint": args.diffusion.name,
        "target": args.target,
        "torch_version": str(torch.__version__),
        "before": before,
        "after": after,
        "flipped_to_target": max(before, key=before.get) != args.target
        and max(after, key=after.get) == args.target,
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "parameters": {
            k: getattr(args, k)
            for k in (
                "particles",
                "batch_size",
                "steps",
                "strength",
                "guidance",
                "proximity",
                "eta",
                "seed",
            )
        },
    }
    print(json.dumps(report, indent=2))
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("image", "classifier", "diffusion", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--strength", type=float, default=0.4)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--guidance", type=float, default=0.2)
    parser.add_argument("--proximity", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.particles < 2 or args.batch_size < 1:
        parser.error("At least two particles and a positive batch size are required")
    if not (0 < args.strength <= 1 and 0 <= args.eta <= 1):
        parser.error("strength must be in (0, 1] and eta in [0, 1]")
    if any(not math.isfinite(v) or v < 0 for v in (args.guidance, args.proximity)):
        parser.error("guidance and proximity must be finite, non-negative numbers")
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        output = Path(staging) / "result"
        output.mkdir()
        run(args, output)
        output.rename(args.output)
