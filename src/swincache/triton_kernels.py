"""
Triton-accelerated kernels for SwinCache.

Three operations replace the Python-level per-window branching:

1. window_similarity_kernel — Fused per-window Frobenius norm computation.
   One Triton program per window, reducing over M²×C elements to produce
   δ_i = ||X_i - X̃_i||_F / (M·√C), then writes a boolean hit mask.

2. gather_miss_windows — Stream compaction: gather miss-window inputs into
   a compact tensor for batched attention (uses torch.index_select).

3. scatter_and_merge — After attention on miss windows, scatter fresh outputs
   back into the full output tensor, filling hit positions with cached values
   (uses torch.index_copy_).

The similarity kernel is the key performance win: it replaces ~840 Python
distance computations with a single GPU kernel launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# ── Kernel 1: Fused window similarity ────────────────────────


@triton.jit
def _window_similarity_kernel(
    x_current_ptr,       # (num_windows, seq_len * C) flattened
    x_cached_ptr,        # (num_windows, seq_len * C) flattened
    delta_out_ptr,       # (num_windows,) output deltas
    hit_mask_out_ptr,    # (num_windows,) output boolean hit mask
    num_elements: tl.constexpr,  # seq_len * C (elements per window)
    inv_norm: tl.constexpr,      # 1.0 / (sqrt(seq_len) * sqrt(C))  -- precomputed
    epsilon,             # hit threshold (runtime value)
    BLOCK_SIZE: tl.constexpr,    # tile size for the reduction
):
    """
    Each program handles one window. Computes:
        delta = sqrt(sum((x_current - x_cached)^2)) * inv_norm
        hit = (delta < epsilon)
    """
    pid = tl.program_id(0)  # window index

    # Base pointers for this window
    base_offset = pid * num_elements

    # Accumulate sum-of-squares over tiles
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for start in range(0, num_elements, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_elements

        x_cur = tl.load(x_current_ptr + base_offset + offsets, mask=mask, other=0.0).to(tl.float32)
        x_cac = tl.load(x_cached_ptr + base_offset + offsets, mask=mask, other=0.0).to(tl.float32)

        diff = x_cur - x_cac
        acc += diff * diff

    # Reduce the BLOCK_SIZE accumulator to a scalar
    sum_sq = tl.sum(acc, axis=0)
    delta = tl.sqrt(sum_sq) * inv_norm

    # Write outputs
    tl.store(delta_out_ptr + pid, delta)
    hit = delta < epsilon
    tl.store(hit_mask_out_ptr + pid, hit)


def window_similarity_kernel(
    x_current: torch.Tensor,
    x_cached: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-window Frobenius distance and hit mask using a fused Triton kernel.

    Args:
        x_current: (num_windows, M*M, C) current window inputs
        x_cached:  (num_windows, M*M, C) cached window inputs
        epsilon:   cache hit threshold

    Returns:
        hit_mask: bool (num_windows,) — True where delta < epsilon
        deltas:   float32 (num_windows,) — per-window normalized Frobenius distance
    """
    assert x_current.shape == x_cached.shape, (
        f"Shape mismatch: {x_current.shape} vs {x_cached.shape}"
    )
    assert x_current.is_cuda, "Triton kernels require CUDA tensors"

    num_windows, seq_len, C = x_current.shape
    num_elements = seq_len * C

    # Ensure contiguous for pointer arithmetic
    x_current_flat = x_current.contiguous().view(num_windows, num_elements)
    x_cached_flat = x_cached.contiguous().view(num_windows, num_elements)

    # Precompute normalization: 1 / (sqrt(seq_len) * sqrt(C))
    # This matches compute_window_delta: delta / (M_sq^0.5 * C^0.5)
    # where M_sq = seq_len (= M*M)
    inv_norm = 1.0 / (seq_len ** 0.5 * C ** 0.5)

    # Output buffers
    deltas = torch.empty(num_windows, device=x_current.device, dtype=torch.float32)
    hit_mask = torch.empty(num_windows, device=x_current.device, dtype=torch.bool)

    # Choose block size: power-of-2, large enough for good occupancy
    # but not larger than num_elements
    BLOCK_SIZE = min(triton.next_power_of_2(num_elements), 4096)

    # Launch: one program per window
    grid = (num_windows,)
    _window_similarity_kernel[grid](
        x_current_flat, x_cached_flat,
        deltas, hit_mask,
        num_elements=num_elements,
        inv_norm=inv_norm,
        epsilon=epsilon,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return hit_mask, deltas


# ── Kernel 2: Gather miss windows (stream compaction) ────────


def gather_miss_windows(
    x_windows: torch.Tensor,
    hit_mask: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Gather only the miss-window inputs into a compact tensor for batched attention.

    Uses torch.index_select (GPU-accelerated, no Python loop).

    Args:
        x_windows: (num_windows, M*M, C) all window inputs
        hit_mask:  bool (num_windows,) — True = hit (skip), False = miss (compute)
        attn_mask: optional (num_windows, M*M, M*M) or similar attention mask

    Returns:
        miss_x:       (num_miss, M*M, C) compact miss-window inputs
        miss_indices: int64 (num_miss,) indices into the original window tensor
        miss_mask:    optional attention mask for miss windows only
    """
    miss_indices = (~hit_mask).nonzero(as_tuple=False).squeeze(1)

    if miss_indices.numel() == 0:
        empty = x_windows[:0]  # empty with correct shape suffix
        return empty, miss_indices, None

    miss_x = torch.index_select(x_windows, 0, miss_indices)

    miss_mask = None
    if attn_mask is not None:
        miss_mask = torch.index_select(attn_mask, 0, miss_indices)

    return miss_x, miss_indices, miss_mask


# ── Kernel 3: Scatter and merge ──────────────────────────────


def scatter_and_merge(
    cached_outputs: torch.Tensor,
    fresh_outputs: torch.Tensor,
    hit_mask: torch.Tensor,
    miss_indices: torch.Tensor,
) -> torch.Tensor:
    """
    Merge cached outputs (for hits) and fresh outputs (for misses) into
    a single output tensor.

    Uses torch.index_copy_ (GPU-accelerated, no Python loop).

    Args:
        cached_outputs: (num_windows, M*M, C) cached attention/MLP outputs
                        (only hit positions need valid data)
        fresh_outputs:  (num_miss, M*M, C) freshly computed outputs for miss windows
        hit_mask:       bool (num_windows,) — True = use cached, False = use fresh
        miss_indices:   int64 (num_miss,) — which positions get fresh outputs

    Returns:
        merged: (num_windows, M*M, C) with hits from cached, misses from fresh
    """
    # Start with cached outputs (hit positions are already correct)
    merged = cached_outputs.clone()

    # Overwrite miss positions with fresh outputs
    if miss_indices.numel() > 0:
        merged.index_copy_(0, miss_indices, fresh_outputs)

    return merged
