"""
Learned linear residual correction for cache hits.

When a cache hit occurs (window input is close but not identical to cached),
the correction refines the cached output:

    Y_i ≈ Ỹ_i + A_l(X_i - X̃_i) + b_l

where A_l ∈ ℝ^{C×C} and b_l ∈ ℝ^C are per-layer learned parameters.
This is a first-order Taylor approximation of the layer function.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class LinearCorrection(nn.Module):
    """
    Per-layer linear correction for cached activations.

    For a window with input perturbation Δ = X_current - X_cached,
    the corrected output is:
        Y_corrected = Y_cached + A @ Δ + b

    where A ∈ ℝ^{C×C} and b ∈ ℝ^C.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        # Initialize A as small identity-like (the Jacobian of a residual
        # network is close to identity)
        self.A = nn.Parameter(torch.eye(dim) * 0.1)
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        cached_output: torch.Tensor,
        input_delta: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply linear correction to cached output.

        Args:
            cached_output: (num_tokens, C) cached window output
            input_delta:   (num_tokens, C) difference X_current - X_cached

        Returns:
            Corrected output (num_tokens, C)
        """
        # correction shape: (num_tokens, C) = (num_tokens, C) @ (C, C)^T + (C,)
        correction = input_delta @ self.A.T + self.b
        return cached_output + correction


class CorrectionBank(nn.Module):
    """
    Collection of LinearCorrection modules, one per Swin block.

    Indexed by (stage, block) tuple.
    """

    def __init__(self, stage_configs: list[tuple[int, int]]):
        """
        Args:
            stage_configs: List of (num_blocks, channel_dim) per stage.
                e.g., [(2, 96), (2, 192), (6, 384)] for Swin-T stages 1-3.
        """
        super().__init__()
        self.corrections = nn.ModuleDict()
        for stage_idx, (num_blocks, dim) in enumerate(stage_configs):
            for block_idx in range(num_blocks):
                key = f"s{stage_idx}_b{block_idx}"
                self.corrections[key] = LinearCorrection(dim)

    def get_correction(self, stage: int, block: int) -> Optional[LinearCorrection]:
        key = f"s{stage}_b{block}"
        if key in self.corrections:
            return self.corrections[key]
        return None

    def forward(
        self,
        stage: int,
        block: int,
        cached_output: torch.Tensor,
        input_delta: torch.Tensor,
    ) -> torch.Tensor:
        """Apply correction for a specific layer."""
        correction = self.get_correction(stage, block)
        if correction is None:
            return cached_output
        return correction(cached_output, input_delta)


def build_correction_bank_for_swin_t() -> CorrectionBank:
    """Build correction bank matching Swin-T architecture (stages 1-3)."""
    return CorrectionBank(
        stage_configs=[
            (2, 96),   # Stage 1: 2 blocks, 96 channels
            (2, 192),  # Stage 2: 2 blocks, 192 channels
            (6, 384),  # Stage 3: 6 blocks, 384 channels
        ]
    )
