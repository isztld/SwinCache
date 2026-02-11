#!/usr/bin/env python3
"""
Train linear correction matrices A_l, b_l for SwinCache.

Hooks into every Swin-T block's WindowAttention module to capture per-window
inputs and outputs, then trains per-layer linear corrections via regression:

    target = Y_pert - Y_orig        (true output delta)
    input  = X_pert - X_orig        (input delta)
    loss   = ||target - (A_l @ input^T)^T - b_l||^2

This is trained online: for each (image, perturbed_image) pair we collect
activations from all blocks in a single forward pass, compute the correction
loss across all layers, and backprop through the correction bank only.

Usage:
    # Default: synthetic images, 5K samples, 10 epochs
    python scripts/train_correction.py

    # Quick smoke test
    python scripts/train_correction.py --num-samples 50 --epochs 2 --val-images 20

    # With ImageNet data
    python scripts/train_correction.py --data-dir /path/to/imagenet/val --num-samples 10000
"""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from swincache.correction import CorrectionBank, build_correction_bank_for_swin_t
from swincache.utils import add_gaussian_noise, jpeg_compress, random_crop_and_resize


# ── Stage metadata ──────────────────────────────────────────

STAGE_DIMS = {0: 96, 1: 192, 2: 384}
STAGE_WINDOWS = {0: 64, 1: 16, 2: 4}


# ── Activation Collection ───────────────────────────────────


class ActivationCollector:
    """
    Register forward hooks on Swin-T's WindowAttention modules to capture
    per-window inputs and outputs at each block.

    Hooks are registered on ``block.attn``, which receives already-partitioned
    window tensors of shape ``(nW*B, M*M, C)``.
    """

    def __init__(self, model: nn.Module, stages: list[int] | None = None):
        self.model = model
        self.stages = stages if stages is not None else [0, 1, 2]
        self.captures: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        self._hooks: list[torch.utils.hooks.RemovableHook] = []

    def register(self) -> None:
        """Register forward hooks on all attention modules in target stages."""
        self.remove()
        for stage_idx, stage in enumerate(self.model.layers):
            if stage_idx not in self.stages:
                continue
            for block_idx, block in enumerate(stage.blocks):
                hook = block.attn.register_forward_hook(
                    self._make_hook(stage_idx, block_idx)
                )
                self._hooks.append(hook)

    def _make_hook(self, stage_idx: int, block_idx: int):
        def hook_fn(module, input_args, output):
            # input_args[0]: (nW*B, M*M, C) — windowed input to attention
            # output:        (nW*B, M*M, C) — attention output
            self.captures[(stage_idx, block_idx)] = {
                "input": input_args[0].detach().cpu(),
                "output": output.detach().cpu(),
            }

        return hook_fn

    def snapshot(self) -> dict[tuple[int, int], dict[str, torch.Tensor]]:
        """Return a deep copy of current captures."""
        return {
            k: {"input": v["input"].clone(), "output": v["output"].clone()}
            for k, v in self.captures.items()
        }

    def clear(self) -> None:
        self.captures.clear()

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ── Perturbation ────────────────────────────────────────────


def apply_random_perturbation(
    img: torch.Tensor, noise_std: float = 0.02
) -> torch.Tensor:
    """
    Apply a random perturbation to an image tensor (C, H, W) in [0, 1].
    Randomly selects from: Gaussian noise (most common), crop+resize, or JPEG.
    """
    choice = random.choice(["noise", "noise", "crop", "jpeg"])
    if choice == "noise":
        return add_gaussian_noise(img, std=noise_std)
    elif choice == "crop":
        return random_crop_and_resize(img, scale=0.95)
    else:
        return jpeg_compress(img, quality=75)


# ── Training Step ───────────────────────────────────────────


def train_one_step(
    correction_bank: CorrectionBank,
    orig_caps: dict[tuple[int, int], dict[str, torch.Tensor]],
    pert_caps: dict[tuple[int, int], dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[torch.Tensor, dict[tuple[int, int], float]]:
    """
    Compute correction loss for one image pair across all blocks.

    For each block (s, b):
        input_delta  = X_pert - X_orig   (nW, M*M, C)
        output_delta = Y_pert - Y_orig   (nW, M*M, C)
        predicted    = input_delta @ A_l^T + b_l
        loss         = MSE(predicted, output_delta)

    Returns:
        total_loss: averaged across blocks (has grad through correction params)
        per_block_losses: dict mapping (stage, block) -> scalar loss value
    """
    per_block_losses = {}
    total_loss = torch.tensor(0.0, device=device)
    num_blocks = 0

    for (s, b) in sorted(orig_caps.keys()):
        input_delta = (
            pert_caps[(s, b)]["input"] - orig_caps[(s, b)]["input"]
        ).to(device)
        output_delta = (
            pert_caps[(s, b)]["output"] - orig_caps[(s, b)]["output"]
        ).to(device)

        correction = correction_bank.get_correction(s, b)
        predicted_delta = input_delta @ correction.A.T + correction.b

        block_loss = F.mse_loss(predicted_delta, output_delta)
        total_loss = total_loss + block_loss
        per_block_losses[(s, b)] = block_loss.item()
        num_blocks += 1

    if num_blocks > 0:
        total_loss = total_loss / num_blocks

    return total_loss, per_block_losses


# ── Data Source ─────────────────────────────────────────────


def make_image_iterator(args, device: torch.device):
    """
    Yield (clean_image, perturbed_image) pairs.
    Images are (1, 3, 224, 224) tensors on `device`.
    """
    if args.data_dir:
        # Real images from ImageNet-style directory
        import timm
        from torchvision import datasets

        # Use a dummy model to get the correct transform
        data_config = timm.data.resolve_data_config(
            timm.create_model(
                "swin_tiny_patch4_window7_224", pretrained=False
            ).pretrained_cfg
        )
        transform = timm.data.create_transform(**data_config, is_training=False)
        dataset = datasets.ImageFolder(args.data_dir, transform=transform)

        for idx in range(min(args.num_samples, len(dataset))):
            img_tensor, _ = dataset[idx]  # (3, 224, 224) normalized
            img_batch = img_tensor.unsqueeze(0).to(device)
            # For real images, perturbation is applied in normalized space
            noise = torch.randn_like(img_batch) * args.noise_std
            img_pert = img_batch + noise
            yield img_batch, img_pert
    else:
        # Synthetic random images
        for _ in range(args.num_samples):
            img = torch.randn(1, 3, 224, 224, device=device).clamp(0, 1)
            img_pert = apply_random_perturbation(
                img.squeeze(0), args.noise_std
            ).unsqueeze(0).to(device)
            yield img, img_pert


# ── Validation ──────────────────────────────────────────────


def validate_correction(
    model: nn.Module,
    collector: ActivationCollector,
    correction_bank: CorrectionBank,
    device: torch.device,
    num_images: int = 100,
    noise_std: float = 0.02,
) -> dict[tuple[int, int], dict[str, float]]:
    """
    Compare direct reuse error vs. corrected reuse error on held-out images.

    Returns per-(stage, block) dict with direct_error, corrected_error, reduction_pct.
    """
    correction_bank.eval()

    direct_errors: dict[tuple[int, int], list[float]] = defaultdict(list)
    corrected_errors: dict[tuple[int, int], list[float]] = defaultdict(list)

    for _ in tqdm(range(num_images), desc="validating"):
        img = torch.randn(1, 3, 224, 224, device=device).clamp(0, 1)
        img_pert = apply_random_perturbation(
            img.squeeze(0), noise_std
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            collector.clear()
            model(img)
            orig_caps = collector.snapshot()

            collector.clear()
            model(img_pert)
            pert_caps = collector.snapshot()

        for (s, b) in orig_caps:
            y_orig = orig_caps[(s, b)]["output"]
            y_pert = pert_caps[(s, b)]["output"]
            x_orig = orig_caps[(s, b)]["input"]
            x_pert = pert_caps[(s, b)]["input"]

            # Direct reuse error: ||Y_pert - Y_orig||  (per-token mean)
            direct_err = (y_pert - y_orig).norm(dim=-1).mean().item()
            direct_errors[(s, b)].append(direct_err)

            # Corrected error
            input_delta = (x_pert - x_orig).to(device)
            output_delta_true = y_pert - y_orig

            correction = correction_bank.get_correction(s, b)
            with torch.no_grad():
                predicted_delta = (
                    input_delta @ correction.A.T + correction.b
                ).cpu()

            corrected_err = (
                (output_delta_true - predicted_delta).norm(dim=-1).mean().item()
            )
            corrected_errors[(s, b)].append(corrected_err)

    results = {}
    for key in sorted(direct_errors.keys()):
        d_err = float(np.mean(direct_errors[key]))
        c_err = float(np.mean(corrected_errors[key]))
        reduction = (d_err - c_err) / d_err * 100 if d_err > 0 else 0.0
        results[key] = {
            "direct_error": d_err,
            "corrected_error": c_err,
            "reduction_pct": reduction,
        }

    return results


def print_validation_results(results: dict) -> None:
    """Pretty-print validation table."""
    print(f"\n{'Block':>12s} {'Direct Err':>12s} {'Corrected':>12s} {'Reduction':>10s}")
    print("-" * 50)
    for (s, b), r in sorted(results.items()):
        print(
            f"  S{s+1}_B{b:<8d}"
            f"{r['direct_error']:>10.6f}  "
            f"{r['corrected_error']:>10.6f}  "
            f"{r['reduction_pct']:>+8.1f}%"
        )

    # Per-stage aggregate
    print(f"\n{'Stage':>12s} {'Direct Err':>12s} {'Corrected':>12s} {'Reduction':>10s}")
    print("-" * 50)
    for s in range(3):
        stage_keys = [(ss, bb) for (ss, bb) in results if ss == s]
        if stage_keys:
            d = np.mean([results[k]["direct_error"] for k in stage_keys])
            c = np.mean([results[k]["corrected_error"] for k in stage_keys])
            red = (d - c) / d * 100 if d > 0 else 0.0
            print(f"  Stage {s+1}     {d:>10.6f}  {c:>10.6f}  {red:>+8.1f}%")


# ── Main ────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Train SwinCache linear correction matrices"
    )
    parser.add_argument(
        "--num-samples", type=int, default=5000, help="Training image pairs"
    )
    parser.add_argument(
        "--noise-std", type=float, default=0.02, help="Perturbation noise std"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument(
        "--val-images", type=int, default=100, help="Validation images"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None, help="ImageNet val dir (optional)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints/correction_bank.pt",
        help="Output checkpoint path",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--log-every", type=int, default=100, help="Log loss every N steps"
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Load Swin-T (frozen — only correction bank is trained)
    import timm

    print("Loading Swin-T...")
    model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Build correction bank
    correction_bank = build_correction_bank_for_swin_t().to(device)
    correction_bank.train()
    optimizer = torch.optim.Adam(correction_bank.parameters(), lr=args.lr)

    num_params = sum(p.numel() for p in correction_bank.parameters())
    print(f"Training linear correction matrices")
    print(f"  Samples: {args.num_samples}, Epochs: {args.epochs}")
    print(f"  Noise std: {args.noise_std}, LR: {args.lr}")
    print(f"  Device: {device}")
    print(f"  Correction params: {num_params:,}")
    print(f"  Data: {'ImageNet (' + args.data_dir + ')' if args.data_dir else 'synthetic'}")

    # Set up activation collector
    collector = ActivationCollector(model)
    collector.register()

    # ── Training Loop ───────────────────────────────────────
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_steps = 0

        pbar = tqdm(
            make_image_iterator(args, device),
            total=args.num_samples,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
        )
        for img, img_pert in pbar:
            # Collect activations (no grad through Swin)
            with torch.no_grad():
                collector.clear()
                model(img)
                orig_caps = collector.snapshot()

                collector.clear()
                model(img_pert)
                pert_caps = collector.snapshot()

            # Backprop through correction bank only
            optimizer.zero_grad()
            loss, _ = train_one_step(correction_bank, orig_caps, pert_caps, device)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_steps += 1

            if epoch_steps % args.log_every == 0:
                pbar.set_postfix(loss=f"{epoch_loss / epoch_steps:.6f}")

        avg = epoch_loss / max(epoch_steps, 1)
        print(f"  Epoch {epoch + 1}: avg_loss = {avg:.6f}")

    # ── Save Checkpoint ─────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(correction_bank.state_dict(), output_path)
    print(f"\nSaved correction bank to {output_path}")

    # ── Validation ──────────────────────────────────────────
    print(
        f"\n=== Validation ({args.val_images} images, noise_std={args.noise_std}) ==="
    )
    val_results = validate_correction(
        model,
        collector,
        correction_bank,
        device,
        num_images=args.val_images,
        noise_std=args.noise_std,
    )
    print_validation_results(val_results)

    # Clean up
    collector.remove()

    print(f"\nTo enable correction, update configs/default.yaml:")
    print(f"  correction:")
    print(f"    checkpoint: {output_path}")
    print(f"  cache:")
    print(f"    use_correction: true")


if __name__ == "__main__":
    main()
