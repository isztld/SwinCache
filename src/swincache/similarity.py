"""
Window similarity computation for cache hit/miss decisions.

The core metric is the normalized Frobenius distance between a window's
current input patches and its cached version:

    δ_i = ||X_i - X̃_i||_F / (M · √C)

A cache hit is declared if δ_i < ε_in.
"""

from __future__ import annotations

from typing import Optional

import torch


def compute_window_delta(
    x_current: torch.Tensor,
    x_cached: torch.Tensor,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Compute per-window input perturbation δ.

    Args:
        x_current: Current window input, shape (num_windows, M*M, C) or (M*M, C)
        x_cached:  Cached window input, same shape
        normalize: If True, normalize by (M · √C) to get per-element RMS

    Returns:
        Scalar or (num_windows,) tensor of δ values
    """
    diff = x_current.float() - x_cached.float()

    if diff.dim() == 2:
        # Single window: (M*M, C)
        delta = torch.norm(diff, p="fro")
        if normalize:
            M_sq, C = diff.shape
            delta = delta / (M_sq**0.5 * C**0.5)
    elif diff.dim() == 3:
        # Batch of windows: (num_windows, M*M, C)
        # Frobenius norm per window
        delta = torch.norm(diff, p="fro", dim=(1, 2))
        if normalize:
            _, M_sq, C = diff.shape
            delta = delta / (M_sq**0.5 * C**0.5)
    else:
        raise ValueError(f"Expected 2D or 3D tensor, got {diff.dim()}D")

    return delta


def window_similarity(
    x_current: torch.Tensor,
    x_cached: torch.Tensor,
    epsilon: float = 0.01,
    metric: str = "frobenius",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Determine cache hits for a batch of windows.

    Args:
        x_current: Current window inputs, (num_windows, M*M, C)
        x_cached:  Cached window inputs, same shape
        epsilon:   Hit threshold
        metric:    Distance metric ("frobenius", "cosine", "l1")

    Returns:
        hits: Boolean tensor (num_windows,) — True = cache hit
        deltas: Float tensor (num_windows,) — per-window distance values
    """
    if metric == "frobenius":
        deltas = compute_window_delta(x_current, x_cached, normalize=True)
    elif metric == "cosine":
        # Flatten each window and compute cosine distance
        flat_curr = x_current.float().flatten(start_dim=1)  # (nw, M*M*C)
        flat_cache = x_cached.float().flatten(start_dim=1)
        cos_sim = torch.nn.functional.cosine_similarity(flat_curr, flat_cache, dim=1)
        deltas = 1.0 - cos_sim  # cosine distance
    elif metric == "l1":
        diff = (x_current.float() - x_cached.float()).abs()
        deltas = diff.mean(dim=(1, 2))  # mean absolute per-element
    else:
        raise ValueError(f"Unknown metric: {metric}")

    hits = deltas < epsilon
    return hits, deltas


def check_sw_msa_hits(
    wmsa_hits: torch.Tensor,
    num_windows_h: int,
    num_windows_w: int,
    shift_size: int,
    window_size: int,
) -> torch.Tensor:
    """
    Determine SW-MSA cache hits given W-MSA hits.

    A shifted window can only hit if ALL original windows it depends on
    are also hits. After cyclic shift by (shift_size, shift_size), each
    shifted window draws from up to 4 original windows.

    Args:
        wmsa_hits:     Boolean (num_windows,) from W-MSA hit check
        num_windows_h: Number of windows vertically
        num_windows_w: Number of windows horizontally
        shift_size:    Shift amount (typically M//2)
        window_size:   Window size M

    Returns:
        sw_hits: Boolean (num_windows,) for shifted windows
    """
    # Reshape hits to 2D grid
    hit_grid = wmsa_hits.view(num_windows_h, num_windows_w)

    # After cyclic shift, each shifted window at position (r, c) depends on
    # original windows at positions determined by the shift overlap.
    # For simplicity, we use a conservative rule: a shifted window at (r, c)
    # requires hits from the 2×2 block of original windows that it overlaps.
    #
    # With cyclic shift of (shift_size, shift_size), shifted window (r, c)
    # overlaps with original windows:
    #   (r, c), (r, c+1 mod W), (r+1 mod H, c), (r+1 mod H, c+1 mod W)
    # but the exact overlap depends on whether shift_size < window_size.

    sw_hits = torch.ones_like(hit_grid, dtype=torch.bool)
    for dr in range(2):
        for dc in range(2):
            shifted = torch.roll(hit_grid, shifts=(-dr, -dc), dims=(0, 1))
            sw_hits = sw_hits & shifted

    return sw_hits.flatten()


class PerceptualHashIndex:
    """
    Optional coarse pre-filter using perceptual hashing.

    For each window, compute a fast hash of the input patches.
    Only perform the expensive Frobenius norm comparison if hashes
    are within Hamming distance threshold.

    This is useful when the cache contains many images and we need
    to find candidate matches quickly.
    """

    def __init__(self, hash_bits: int = 64):
        self.hash_bits = hash_bits
        self._hashes: dict[tuple, int] = {}  # cache_key -> hash value

    def compute_hash(self, window_input: torch.Tensor) -> int:
        """
        Compute a fast hash of a window's input patches.
        Uses average hash: downsample to hash_bits values, threshold at mean.
        """
        flat = window_input.float().mean(dim=-1)  # (M*M,) — average over channels
        # Adaptive pooling to hash_bits dimensions
        if flat.numel() > self.hash_bits:
            flat = torch.nn.functional.adaptive_avg_pool1d(
                flat.unsqueeze(0).unsqueeze(0), self.hash_bits
            ).squeeze()
        mean_val = flat.mean()
        bits = (flat > mean_val).int()
        # Pack into single integer
        hash_val = 0
        for b in bits:
            hash_val = (hash_val << 1) | b.item()
        return hash_val

    def hamming_distance(self, h1: int, h2: int) -> int:
        """Hamming distance between two hashes."""
        return bin(h1 ^ h2).count("1")

    def store(self, key: tuple, window_input: torch.Tensor) -> None:
        self._hashes[key] = self.compute_hash(window_input)

    def is_candidate(
        self, key: tuple, window_input: torch.Tensor, max_distance: int = 5
    ) -> bool:
        """Check if a cached entry is a plausible match (coarse filter)."""
        if key not in self._hashes:
            return False
        new_hash = self.compute_hash(window_input)
        return self.hamming_distance(new_hash, self._hashes[key]) <= max_distance

    def clear(self) -> None:
        self._hashes.clear()
