#!/usr/bin/env python3
"""
SwinCache benchmarking script.

Compares baseline Swin-T vs. SwinCache on image pairs with various perturbations.
Measures: accuracy delta, wall-clock speedup, per-stage hit rates, memory.

Usage:
    # Basic (no ImageNet, synthetic test)
    python scripts/benchmark.py --synthetic

    # Fake-data smoke test (no download needed)
    python scripts/benchmark.py --fake-data --num-images 20

    # CIFAR-10 (auto-downloads)
    python scripts/benchmark.py --cifar10 --num-images 50

    # Full ImageNet benchmark
    python scripts/benchmark.py --data-dir /path/to/imagenet/val --epsilon 0.01

    # Compare mode (per-image logit analysis)
    python scripts/benchmark.py --fake-data --num-images 20 --compare

    # Sweep epsilon values
    python scripts/benchmark.py --sweep --num-images 10
"""

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.utils.data
import numpy as np
from tqdm import tqdm

from swincache.swin_cached import CachedSwinTransformer
from swincache.utils import (
    add_gaussian_noise,
    random_crop_and_resize,
    jpeg_compress,
    estimate_savings,
)


# ── Stage metadata for display ──────────────────────────────

STAGE_INFO = {
    0: {"spatial": "56x56", "windows": 64},
    1: {"spatial": "28x28", "windows": 16},
    2: {"spatial": "14x14", "windows": 4},
}


# ── Dataset Loading ─────────────────────────────────────────


def load_dataset(args, transform) -> torch.utils.data.Dataset:
    """Load dataset based on CLI flags. Returns a standard Dataset."""
    from torchvision import datasets

    if args.data_dir:
        dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    elif args.fake_data:
        n = args.num_images if args.num_images else 100
        dataset = datasets.FakeData(
            size=n,
            image_size=(3, 224, 224),
            num_classes=1000,
            transform=transform,
        )
    elif args.cifar10:
        from torchvision import transforms

        # CIFAR-10 is 32x32 — resize to 224 for Swin-T
        cifar_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=transform.transforms[-1].mean if hasattr(transform, 'transforms') else [0.485, 0.456, 0.406],
                std=transform.transforms[-1].std if hasattr(transform, 'transforms') else [0.229, 0.224, 0.225],
            ),
        ])
        dataset = datasets.CIFAR10(
            root="data", train=False, download=True, transform=cifar_transform,
        )
    else:
        raise ValueError("No dataset specified. Use --data-dir, --fake-data, or --cifar10.")

    # Limit to first N images
    if args.num_images and len(dataset) > args.num_images:
        dataset = torch.utils.data.Subset(dataset, range(args.num_images))

    return dataset


# ── Perturbation Functions ──────────────────────────────────


def _get_timm_mean_std(data_config: dict):
    """Extract mean/std tensors from timm data config."""
    mean = torch.tensor(data_config.get("mean", [0.485, 0.456, 0.406])).view(3, 1, 1)
    std = torch.tensor(data_config.get("std", [0.229, 0.224, 0.225])).view(3, 1, 1)
    return mean, std


def make_perturbation_fn(
    args, data_config: dict,
) -> tuple[str, Callable[[torch.Tensor], torch.Tensor]]:
    """
    Create a perturbation function based on CLI args.

    Returns (description_string, perturbation_fn).
    Perturbation is applied to normalized tensors (post-transform).
    """
    pert_type = args.perturbation

    if pert_type == "none":
        return "none (identical)", lambda x: x.clone()

    if pert_type == "noise":
        std = args.noise_std
        desc = f"noise_{std}"
        return desc, lambda x: x + torch.randn_like(x) * std

    if pert_type == "crop":
        desc = "crop_0.95"
        return desc, lambda x: random_crop_and_resize(x, scale=0.95)

    if pert_type == "jpeg":
        mean, std = _get_timm_mean_std(data_config)

        def jpeg_pert(x: torch.Tensor) -> torch.Tensor:
            # Denormalize to [0, 1]
            device = x.device
            m, s = mean.to(device), std.to(device)
            x_01 = x * s + m
            x_01 = x_01.clamp(0, 1)
            # JPEG compress
            x_jpg = jpeg_compress(x_01, quality=75)
            # Renormalize
            return (x_jpg.to(device) - m) / s

        return "jpeg_q75", jpeg_pert

    raise ValueError(f"Unknown perturbation type: {pert_type}")


# ── Accuracy Helpers ────────────────────────────────────────


def topk_correct(logits: torch.Tensor, label: int, k: int = 1) -> bool:
    """Check if the correct label is in the top-k predictions."""
    _, topk_ids = logits.topk(k, dim=-1)
    return label in topk_ids[0].tolist()


def aggregate_per_stage_stats(per_stage_list: list[dict]) -> dict:
    """Aggregate per-stage stats across multiple images."""
    agg: dict[int, dict[str, int]] = {}
    for ps in per_stage_list:
        for stage_idx, stats in ps.items():
            if stage_idx not in agg:
                agg[stage_idx] = {"checked": 0, "hit": 0}
            agg[stage_idx]["checked"] += stats["checked"]
            agg[stage_idx]["hit"] += stats["hit"]

    result = {}
    for stage_idx in sorted(agg.keys()):
        checked = agg[stage_idx]["checked"]
        hit = agg[stage_idx]["hit"]
        result[stage_idx] = {
            "checked": checked,
            "hit": hit,
            "hit_rate": hit / checked if checked > 0 else 0.0,
        }
    return result


# ── Dataset Benchmark ───────────────────────────────────────


def benchmark_dataset(
    model: CachedSwinTransformer,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    pert_fn: Callable,
    pert_desc: str,
    epsilon: float,
) -> dict:
    """Run full benchmark on a dataset: baseline vs cached accuracy + per-stage stats."""
    print(f"\n=== Dataset Benchmark (perturbation={pert_desc}, epsilon={epsilon}) ===")

    baseline_top1 = 0
    baseline_top5 = 0
    cached_top1 = 0
    cached_top5 = 0
    total = 0

    per_stage_all = []
    hit_rates = []
    baseline_times = []
    cached_times = []

    for i, (img, label) in enumerate(tqdm(loader, desc="benchmark")):
        img = img.to(device)
        label_val = label.item() if isinstance(label, torch.Tensor) else label

        # Apply perturbation
        img_pert = pert_fn(img)

        # 1. Baseline: run perturbed image without cache
        model.disable_cache()
        t0 = time.perf_counter()
        with torch.no_grad():
            baseline_logits = model(img_pert)
        baseline_times.append(time.perf_counter() - t0)

        # 2. Cache populate: run clean image
        model.enable_cache()
        model.prepare(f"ref_{i}", img)
        with torch.no_grad():
            model(img)

        # 3. Cached: run perturbed image with reference
        model.prepare(f"query_{i}", img_pert, reference_id=f"ref_{i}")
        t0 = time.perf_counter()
        with torch.no_grad():
            cached_logits = model(img_pert)
        cached_times.append(time.perf_counter() - t0)

        # 4. Accumulate accuracy
        baseline_top1 += topk_correct(baseline_logits, label_val, k=1)
        baseline_top5 += topk_correct(baseline_logits, label_val, k=5)
        cached_top1 += topk_correct(cached_logits, label_val, k=1)
        cached_top5 += topk_correct(cached_logits, label_val, k=5)
        total += 1

        # 5. Per-stage hit rates
        stats = model.last_pass_stats
        hit_rates.append(stats["hit_rate"])
        per_stage_all.append(stats["per_stage"])

        # Clear cache periodically to bound memory
        if (i + 1) % 50 == 0:
            model.clear_cache()

    # Aggregate
    agg_per_stage = aggregate_per_stage_stats(per_stage_all)

    results = {
        "num_images": total,
        "perturbation": pert_desc,
        "epsilon": epsilon,
        "baseline_top1": baseline_top1 / total if total > 0 else 0,
        "baseline_top5": baseline_top5 / total if total > 0 else 0,
        "cached_top1": cached_top1 / total if total > 0 else 0,
        "cached_top5": cached_top5 / total if total > 0 else 0,
        "top1_delta": (cached_top1 - baseline_top1) / total if total > 0 else 0,
        "top5_delta": (cached_top5 - baseline_top5) / total if total > 0 else 0,
        "mean_hit_rate": float(np.mean(hit_rates)) if hit_rates else 0,
        "mean_baseline_ms": float(np.mean(baseline_times) * 1000) if baseline_times else 0,
        "mean_cached_ms": float(np.mean(cached_times) * 1000) if cached_times else 0,
        "speedup": float(np.mean(baseline_times) / np.mean(cached_times))
        if cached_times and np.mean(cached_times) > 0
        else 0,
        "per_stage": {str(k): v for k, v in agg_per_stage.items()},
    }

    print_benchmark_results(results, agg_per_stage)
    return results


def print_benchmark_results(results: dict, per_stage: dict) -> None:
    """Pretty-print benchmark results."""
    n = results["num_images"]
    pert = results["perturbation"]
    eps = results["epsilon"]
    print(f"\n=== Results (N={n}, perturbation={pert}, epsilon={eps}) ===")
    print(f"{'':20s} {'Baseline':>10s} {'Cached':>10s} {'Delta':>10s}")
    print(
        f"{'Top-1 Accuracy':20s} {results['baseline_top1']:>9.1%} "
        f"{results['cached_top1']:>9.1%} "
        f"{results['top1_delta']:>+9.1%}"
    )
    print(
        f"{'Top-5 Accuracy':20s} {results['baseline_top5']:>9.1%} "
        f"{results['cached_top5']:>9.1%} "
        f"{results['top5_delta']:>+9.1%}"
    )
    print(f"\n{'Timing':20s} {results['mean_baseline_ms']:>8.1f}ms "
          f"{results['mean_cached_ms']:>8.1f}ms  "
          f"{results['speedup']:.2f}x")

    print("\nPer-Stage Hit Rates:")
    for stage_idx in sorted(per_stage.keys()):
        info = STAGE_INFO.get(stage_idx, {"spatial": "?", "windows": "?"})
        s = per_stage[stage_idx]
        print(
            f"  Stage {stage_idx + 1} ({info['spatial']}, {info['windows']:>2d} win): "
            f"{s['hit_rate']:>6.1%}"
        )
    agg_hit = results["mean_hit_rate"]
    print(f"  {'Aggregate':24s}: {agg_hit:>6.1%}")


# ── Compare Mode ────────────────────────────────────────────


def compare_dataset(
    model: CachedSwinTransformer,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    pert_fn: Callable,
    pert_desc: str,
    epsilon: float,
) -> dict:
    """Per-image logit comparison between baseline and cached inference."""
    print(f"\n=== Compare Mode (perturbation={pert_desc}, epsilon={epsilon}) ===")

    per_image = []

    for i, (img, label) in enumerate(tqdm(loader, desc="compare")):
        img = img.to(device)
        label_val = label.item() if isinstance(label, torch.Tensor) else label

        img_pert = pert_fn(img)

        # Baseline
        model.disable_cache()
        with torch.no_grad():
            baseline_logits = model(img_pert)

        # Cache populate
        model.enable_cache()
        model.prepare(f"ref_{i}", img)
        with torch.no_grad():
            model(img)

        # Cached
        model.prepare(f"query_{i}", img_pert, reference_id=f"ref_{i}")
        with torch.no_grad():
            cached_logits = model(img_pert)

        stats = model.last_pass_stats
        baseline_pred = baseline_logits.argmax(dim=-1).item()
        cached_pred = cached_logits.argmax(dim=-1).item()
        logit_delta = (cached_logits - baseline_logits).norm().item()

        per_image.append({
            "index": i,
            "label": label_val,
            "baseline_pred": baseline_pred,
            "cached_pred": cached_pred,
            "flipped": baseline_pred != cached_pred,
            "logit_delta": logit_delta,
            "hit_rate": stats["hit_rate"],
        })

        # Clear cache periodically
        if (i + 1) % 50 == 0:
            model.clear_cache()

    print_compare_results(per_image)
    return {"per_image": per_image}


def print_compare_results(per_image: list[dict]) -> None:
    """Pretty-print compare mode results."""
    n = len(per_image)
    if n == 0:
        print("No images processed.")
        return

    deltas = [p["logit_delta"] for p in per_image]
    flipped = [p for p in per_image if p["flipped"]]
    num_flipped = len(flipped)

    print(f"\n=== Compare Summary (N={n}) ===")
    print(f"Mean logit delta (L2):   {np.mean(deltas):.4f}")
    print(f"Max logit delta (L2):    {np.max(deltas):.4f}")
    print(f"Top-1 prediction flips:  {num_flipped}/{n} ({num_flipped / n:.1%})")

    if flipped:
        print("\nFlipped images:")
        for p in flipped:
            print(
                f"  #{p['index']}: label={p['label']} "
                f"baseline={p['baseline_pred']} cached={p['cached_pred']} "
                f"delta={p['logit_delta']:.3f} hit_rate={p['hit_rate']:.1%}"
            )


# ── Existing Modes (preserved) ──────────────────────────────


def synthetic_benchmark(model: CachedSwinTransformer, device: torch.device, num_images: int = 50):
    """Run benchmark on synthetic random images with controlled perturbations."""
    print("\n=== Synthetic Benchmark ===")
    print(f"Device: {device}, Num images: {num_images}")

    perturbation_configs = [
        ("identical", lambda x: x.clone()),
        ("noise_0.01", lambda x: add_gaussian_noise(x, std=0.01)),
        ("noise_0.02", lambda x: add_gaussian_noise(x, std=0.02)),
        ("noise_0.05", lambda x: add_gaussian_noise(x, std=0.05)),
        ("crop_0.95", lambda x: random_crop_and_resize(x, scale=0.95)),
        ("crop_0.90", lambda x: random_crop_and_resize(x, scale=0.90)),
    ]

    results = {}

    for pert_name, pert_fn in perturbation_configs:
        print(f"\n--- Perturbation: {pert_name} ---")
        model.clear_cache()

        hit_rates = []
        output_deltas = []
        cache_times = []
        baseline_times = []

        for i in tqdm(range(num_images), desc=pert_name):
            # Generate random image
            img_orig = torch.randn(1, 3, 224, 224, device=device).clamp(0, 1)
            img_pert = pert_fn(img_orig.squeeze(0)).unsqueeze(0).to(device)

            # Baseline: two separate forward passes (no caching)
            model.disable_cache()
            t0 = time.perf_counter()
            with torch.no_grad():
                out_baseline = model(img_pert)
            t_baseline = time.perf_counter() - t0
            baseline_times.append(t_baseline)

            # Cached: first pass populates cache, second uses it
            model.enable_cache()

            # Pass 1: populate cache with original
            model.prepare(f"orig_{i}", img_orig)
            with torch.no_grad():
                out_orig = model(img_orig)

            # Pass 2: use cache for perturbed
            model.prepare(f"pert_{i}", img_pert, reference_id=f"orig_{i}")
            t0 = time.perf_counter()
            with torch.no_grad():
                out_cached = model(img_pert)
            t_cached = time.perf_counter() - t0
            cache_times.append(t_cached)

            # Record stats
            stats = model.last_pass_stats
            hit_rates.append(stats["hit_rate"])

            # Output difference (L2 relative)
            delta = (out_cached - out_baseline).norm() / (out_baseline.norm() + 1e-8)
            output_deltas.append(delta.item())

        results[pert_name] = {
            "mean_hit_rate": float(np.mean(hit_rates)),
            "mean_output_delta": float(np.mean(output_deltas)),
            "max_output_delta": float(np.max(output_deltas)),
            "mean_baseline_ms": float(np.mean(baseline_times) * 1000),
            "mean_cached_ms": float(np.mean(cache_times) * 1000),
            "speedup": float(np.mean(baseline_times) / np.mean(cache_times))
            if np.mean(cache_times) > 0
            else 0,
        }

        r = results[pert_name]
        print(f"  Hit rate:     {r['mean_hit_rate']:.1%}")
        print(f"  Output delta: {r['mean_output_delta']:.6f} (max: {r['max_output_delta']:.6f})")
        print(f"  Baseline:     {r['mean_baseline_ms']:.1f}ms")
        print(f"  Cached:       {r['mean_cached_ms']:.1f}ms")
        print(f"  Speedup:      {r['speedup']:.2f}x")

    # Cache memory
    print(f"\nCache memory: {model.cache_stats['memory_mb']:.1f} MB")
    print(f"Cache entries: {model.cache_stats['num_entries']}")

    return results


def epsilon_sweep(model: CachedSwinTransformer, device: torch.device, num_images: int = 20):
    """Sweep epsilon values and measure accuracy vs hit rate tradeoff."""
    print("\n=== Epsilon Sweep ===")
    epsilons = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]

    results = {}
    for eps in epsilons:
        model.set_epsilon(eps)
        model.clear_cache()

        hit_rates = []
        output_deltas = []

        for i in range(num_images):
            img_orig = torch.randn(1, 3, 224, 224, device=device).clamp(0, 1)
            img_pert = add_gaussian_noise(img_orig.squeeze(0), std=0.02).unsqueeze(0)

            # Baseline
            model.disable_cache()
            with torch.no_grad():
                out_baseline = model(img_pert.to(device))

            # Cached
            model.enable_cache()
            model.prepare(f"orig_{i}", img_orig)
            with torch.no_grad():
                model(img_orig)

            model.prepare(f"pert_{i}", img_pert, reference_id=f"orig_{i}")
            with torch.no_grad():
                out_cached = model(img_pert.to(device))

            hit_rates.append(model.last_pass_stats["hit_rate"])
            delta = (out_cached - out_baseline).norm() / (out_baseline.norm() + 1e-8)
            output_deltas.append(delta.item())

        results[eps] = {
            "mean_hit_rate": float(np.mean(hit_rates)),
            "mean_output_delta": float(np.mean(output_deltas)),
        }
        print(f"  ε={eps:.3f}: hit_rate={np.mean(hit_rates):.1%}, delta={np.mean(output_deltas):.6f}")

    return results


# ── Main ────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="SwinCache Benchmark")
    parser.add_argument("--data-dir", type=str, help="ImageNet val directory (ImageFolder layout)")
    parser.add_argument("--fake-data", action="store_true", help="Use FakeData dataset (no download)")
    parser.add_argument("--cifar10", action="store_true", help="Use CIFAR-10 test set (auto-downloads)")
    parser.add_argument("--compare", action="store_true", help="Per-image logit comparison mode")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic benchmark")
    parser.add_argument("--sweep", action="store_true", help="Run epsilon sweep")
    parser.add_argument("--perturbation", type=str, default="noise",
                        choices=["noise", "crop", "jpeg", "none"],
                        help="Perturbation type for dataset benchmarks")
    parser.add_argument("--noise-std", type=float, default=0.01, help="Gaussian noise std")
    parser.add_argument("--epsilon", type=float, default=0.01, help="Cache threshold")
    parser.add_argument("--num-images", type=int, default=None, help="Limit to first N images")
    parser.add_argument("--device", type=str, default="auto", help="Device (cuda/cpu/auto)")
    parser.add_argument("--backend", type=str, default="hooks", choices=["hooks", "triton"],
                        help="Cache backend: 'hooks' (Python monkey-patch) or 'triton' (fused GPU kernels)")
    parser.add_argument("--output", type=str, default="benchmarks/results/benchmark.json")
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load model
    print(f"Loading Swin-T (backend={args.backend})...")
    if args.backend == "triton":
        from swincache.swin_cached_triton import TritonCachedSwinTransformer
        model = TritonCachedSwinTransformer.from_pretrained()
    else:
        model = CachedSwinTransformer.from_pretrained()
    model = model.to(device)
    model.eval()
    model.set_epsilon(args.epsilon)
    print(model)

    all_results = {"config": {"epsilon": args.epsilon, "device": str(device), "backend": args.backend}}

    has_dataset = args.data_dir or args.fake_data or args.cifar10

    # Existing synthetic mode — run when explicitly requested or when no dataset/compare flags
    if args.synthetic or (not has_dataset and not args.compare):
        num = args.num_images if args.num_images else 50
        all_results["synthetic"] = synthetic_benchmark(model, device, num)

    if args.sweep:
        num = min(args.num_images, 20) if args.num_images else 20
        all_results["epsilon_sweep"] = epsilon_sweep(model, device, num)

    # Dataset-based modes
    if has_dataset:
        import timm

        data_config = timm.data.resolve_data_config(model.swin.pretrained_cfg)
        transform = timm.data.create_transform(**data_config, is_training=False)
        dataset = load_dataset(args, transform)
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        pert_desc, pert_fn = make_perturbation_fn(args, data_config)

        if args.compare:
            all_results["compare"] = compare_dataset(
                model, loader, device, pert_fn, pert_desc, args.epsilon,
            )
        else:
            all_results["dataset"] = benchmark_dataset(
                model, loader, device, pert_fn, pert_desc, args.epsilon,
            )

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
