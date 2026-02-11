#!/usr/bin/env python3
"""
Empirically measure Lipschitz constants (spectral norms) of Swin-T layers.

This validates the theoretical bounds from the paper by measuring actual
spectral norms of W_Q, W_K, W_V, and MLP weight matrices across all blocks.

Usage:
    python scripts/profile_lipschitz.py
"""

import json

import torch
from swincache.utils import measure_spectral_norms


def main():
    import timm

    print("Loading Swin-T...")
    model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True)
    model.eval()

    print("\nMeasuring spectral norms of projection matrices...\n")
    norms = measure_spectral_norms(model)

    print(f"{'Stage':>5} {'Block':>5} {'σ(W_Q)':>10} {'σ(W_K)':>10} {'σ(W_V)':>10} {'dim':>6}")
    print("-" * 50)
    for (stage, block), n in sorted(norms.items()):
        print(
            f"{stage+1:>5} {block:>5} {n['sigma_Q']:>10.3f} {n['sigma_K']:>10.3f} "
            f"{n['sigma_V']:>10.3f} {n['dim']:>6}"
        )

    # Estimate Lipschitz constants
    print("\n\nEstimated per-block attention Lipschitz constants (L_attn):")
    print("(Using L_attn ≤ (1 + M² · σ_Q · σ_K · R / √d_k) · σ_V)")
    print("Assuming R=10 (bounded input norm), M=7, d_k = C/num_heads\n")

    M = 7
    R = 10
    num_heads_per_stage = {0: 3, 1: 6, 2: 12, 3: 24}

    for (stage, block), n in sorted(norms.items()):
        d_k = n["dim"] / num_heads_per_stage.get(stage, 3)
        L_attn = (1 + M**2 * n["sigma_Q"] * n["sigma_K"] * R / (d_k**0.5)) * n["sigma_V"]
        print(f"  Stage {stage+1}, Block {block}: L_attn ≈ {L_attn:.1f}")

    # Save results
    output = {
        str(k): v for k, v in norms.items()
    }
    with open("benchmarks/results/lipschitz_norms.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nSaved to benchmarks/results/lipschitz_norms.json")


if __name__ == "__main__":
    main()
