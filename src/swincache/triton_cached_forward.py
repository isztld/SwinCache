"""
Triton-accelerated cached forward pass for a SwinTransformerBlock.

Replaces the Python-level per-window branching in hooks.py with:
1. A single Triton kernel launch for similarity (all windows in parallel)
2. torch.index_select / torch.index_copy_ for gather/scatter
3. Batched attention/MLP only on miss windows

Three fast paths:
- All hit:  skip attention+MLP entirely, return cached block output + residual
- All miss: run standard forward (zero overhead vs baseline)
- Mixed:    gather miss windows → run attention on compact tensor → scatter back
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.swin_transformer import window_partition, window_reverse

from swincache.cache import WindowCache, BlockCacheEntry
from swincache.triton_kernels import (
    window_similarity_kernel,
    gather_miss_windows,
    scatter_and_merge,
)


def _build_reference_tensors(
    cache: WindowCache,
    ref_id: str,
    stage_idx: int,
    block_idx: int,
    num_windows: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """
    Bulk-fetch cached inputs and outputs for all windows from the reference image.

    Uses block-level cache (single dict lookup) instead of per-window lookups.

    Returns:
        ref_inputs:       (num_windows, M*M, C) or None if no valid entries
        ref_attn_outputs: (num_windows, M*M, C) or None
        ref_mlp_outputs:  (num_windows, M*M, C) or None
        ref_valid:        bool (num_windows,) — True if cache entry exists for this window
        mlp_valid:        bool (num_windows,) — True if MLP output is cached for this window
    """
    # Single dict lookup + lock acquisition — replaces nW individual cache.get() calls
    block_entry = cache.get_block(ref_id, stage_idx, block_idx)

    if block_entry is None:
        ref_valid = torch.zeros(num_windows, dtype=torch.bool, device=device)
        mlp_valid = torch.zeros(num_windows, dtype=torch.bool, device=device)
        return None, None, None, ref_valid, mlp_valid

    # Block entry stores all windows — all are valid
    ref_valid = torch.ones(num_windows, dtype=torch.bool, device=device)

    # Tensors are already stacked on GPU — just ensure correct device
    ref_inputs = block_entry.input_patches.to(device=device, dtype=torch.float32)
    ref_attn_outputs = block_entry.output_activations.to(device=device, dtype=torch.float32)

    if block_entry.mlp_output is not None:
        ref_mlp_outputs = block_entry.mlp_output.to(device=device, dtype=torch.float32)
        mlp_valid = torch.ones(num_windows, dtype=torch.bool, device=device)
    else:
        ref_mlp_outputs = torch.zeros_like(ref_inputs)
        mlp_valid = torch.zeros(num_windows, dtype=torch.bool, device=device)

    return ref_inputs, ref_attn_outputs, ref_mlp_outputs, ref_valid, mlp_valid


def triton_cached_block_forward(
    block: nn.Module,
    x: torch.Tensor,
    cache: WindowCache,
    image_id: str,
    reference_id: Optional[str],
    stage_idx: int,
    block_idx: int,
    epsilon: float,
    stats: dict,
) -> torch.Tensor:
    """
    Triton-accelerated cached forward for a single SwinTransformerBlock.

    Instead of Python-level per-window branching (840+ function calls),
    this uses:
    - 1 Triton kernel launch for similarity across all windows
    - torch.index_select for gather
    - torch.index_copy_ for scatter
    - Batched attention on only the miss windows

    Args:
        block:        The SwinTransformerBlock module
        x:            Input tensor (B, H, W, C)
        cache:        WindowCache instance
        image_id:     ID for current image
        reference_id: ID of reference image in cache (or None for populate mode)
        stage_idx:    Stage index (0-based)
        block_idx:    Block index within stage
        epsilon:      Cache hit threshold
        stats:        Mutable dict to accumulate hit/miss stats

    Returns:
        Output tensor (B, H, W, C) with residual connections applied
    """
    B, H, W, C = x.shape
    device = x.device

    # ── 1. LayerNorm ──
    x_normed = block.norm1(x)

    # ── 2. Cyclic shift (SW-MSA) ──
    has_shift = any(block.shift_size)
    if has_shift:
        shifted_x = torch.roll(
            x_normed,
            shifts=(-block.shift_size[0], -block.shift_size[1]),
            dims=(1, 2),
        )
    else:
        shifted_x = x_normed

    # ── 3. Pad if needed ──
    pad_h = (block.window_size[0] - H % block.window_size[0]) % block.window_size[0]
    pad_w = (block.window_size[1] - W % block.window_size[1]) % block.window_size[1]
    if pad_h > 0 or pad_w > 0:
        shifted_x = F.pad(shifted_x, (0, 0, 0, pad_w, 0, pad_h))
    _, Hp, Wp, _ = shifted_x.shape

    # ── 4. Window partition ──
    x_windows = window_partition(shifted_x, block.window_size)
    x_windows = x_windows.view(-1, block.window_area, C)  # (nW*B, M*M, C)
    nW = x_windows.shape[0] // B

    # ── 5. Cache similarity check ──
    mlp_valid = torch.zeros(nW, dtype=torch.bool, device=device)

    if reference_id is not None:
        ref_inputs, ref_attn_out, ref_mlp_out, ref_valid, mlp_valid = _build_reference_tensors(
            cache, reference_id, stage_idx, block_idx, nW, device,
        )

        if ref_inputs is not None and ref_valid.all():
            # All reference entries exist — use Triton fused similarity
            hit_mask, deltas = window_similarity_kernel(
                x_windows[:nW],  # first image only (B=1 for PoC)
                ref_inputs,
                epsilon,
            )
        elif ref_inputs is not None:
            # Some entries missing — similarity only on valid entries
            hit_mask = torch.zeros(nW, dtype=torch.bool, device=device)
            deltas = torch.full((nW,), float('inf'), device=device)

            valid_idx = ref_valid.nonzero(as_tuple=False).squeeze(1)
            if valid_idx.numel() > 0:
                valid_current = torch.index_select(x_windows[:nW], 0, valid_idx)
                valid_cached = torch.index_select(ref_inputs, 0, valid_idx)
                valid_hits, valid_deltas = window_similarity_kernel(
                    valid_current, valid_cached, epsilon,
                )
                hit_mask.index_copy_(0, valid_idx, valid_hits)
                deltas.index_copy_(0, valid_idx, valid_deltas)
        else:
            # No reference data at all
            hit_mask = torch.zeros(nW, dtype=torch.bool, device=device)
            ref_attn_out = None
            ref_mlp_out = None
    else:
        # Populate mode — all misses
        hit_mask = torch.zeros(nW, dtype=torch.bool, device=device)
        ref_attn_out = None
        ref_mlp_out = None
        ref_inputs = None
        ref_valid = torch.zeros(nW, dtype=torch.bool, device=device)

    # ── Update stats ──
    num_hit = int(hit_mask.sum().item())
    num_miss = nW - num_hit
    stats["windows_checked"] = stats.get("windows_checked", 0) + nW
    stats["windows_hit"] = stats.get("windows_hit", 0) + num_hit
    stats["windows_missed"] = stats.get("windows_missed", 0) + num_miss
    ps_checked = stats.setdefault("per_stage_checked", {})
    ps_hit = stats.setdefault("per_stage_hit", {})
    ps_missed = stats.setdefault("per_stage_missed", {})
    ps_checked[stage_idx] = ps_checked.get(stage_idx, 0) + nW
    ps_hit[stage_idx] = ps_hit.get(stage_idx, 0) + num_hit
    ps_missed[stage_idx] = ps_missed.get(stage_idx, 0) + num_miss

    # ── 6. Selective attention: 3 fast paths ──
    if num_miss == nW:
        # ALL MISS — standard forward, zero overhead
        attn_mask = getattr(block, 'attn_mask', None)
        if getattr(block, "dynamic_mask", False):
            attn_mask = block.get_attn_mask(shifted_x)
        attn_windows = block.attn(x_windows, mask=attn_mask)
    elif num_miss == 0:
        # ALL HIT — skip attention entirely
        attn_windows = ref_attn_out.unsqueeze(0).expand(B, -1, -1, -1).reshape(-1, block.window_area, C) \
            if B > 1 else ref_attn_out
    else:
        # MIXED — gather miss windows, run attention, scatter back
        miss_x, miss_indices, miss_mask = gather_miss_windows(
            x_windows[:nW], hit_mask,
            attn_mask=block.attn_mask if hasattr(block, 'attn_mask') and block.attn_mask is not None else None,
        )

        # Handle dynamic mask
        if getattr(block, "dynamic_mask", False):
            full_mask = block.get_attn_mask(shifted_x)
            if full_mask is not None:
                miss_mask = torch.index_select(full_mask, 0, miss_indices)

        # Run attention ONLY on miss windows
        fresh_attn = block.attn(miss_x, mask=miss_mask)

        # Scatter: merge cached hits with fresh misses
        attn_windows = scatter_and_merge(
            ref_attn_out,  # cached outputs for hit positions
            fresh_attn,
            hit_mask,
            miss_indices,
        )

    # ── 7. Window reverse + unpad + unshift ──
    attn_2d = attn_windows.view(-1, block.window_size[0], block.window_size[1], C)
    shifted_out = window_reverse(attn_2d, block.window_size, Hp, Wp)
    shifted_out = shifted_out[:, :H, :W, :].contiguous()

    if has_shift:
        attn_spatial = torch.roll(shifted_out, shifts=block.shift_size, dims=(1, 2))
    else:
        attn_spatial = shifted_out

    # Attention residual
    x = x + block.drop_path1(attn_spatial)

    # ── 8. MLP path (selective skip for full hits) ──
    # Full hit = attention hit AND MLP output cached for that specific window
    full_hit = hit_mask & mlp_valid
    needs_mlp = ~full_hit

    # Re-partition x (after attn residual) for MLP
    if has_shift:
        x_for_mlp = torch.roll(
            x, shifts=(-block.shift_size[0], -block.shift_size[1]), dims=(1, 2),
        )
    else:
        x_for_mlp = x
    if pad_h > 0 or pad_w > 0:
        x_for_mlp = F.pad(x_for_mlp, (0, 0, 0, pad_w, 0, pad_h))

    x_mlp_win = window_partition(x_for_mlp, block.window_size)
    x_mlp_win = x_mlp_win.view(-1, block.window_area, C)

    num_needs_mlp = int(needs_mlp.sum().item())

    if num_needs_mlp == nW:
        # All need MLP — standard path
        mlp_windows = block.mlp(block.norm2(x_mlp_win))
    elif num_needs_mlp == 0:
        # All MLP cached — skip entirely
        mlp_windows = ref_mlp_out.unsqueeze(0).expand(B, -1, -1, -1).reshape(-1, block.window_area, C) \
            if B > 1 else ref_mlp_out
    else:
        # Mixed — gather/compute/scatter for MLP
        mlp_miss_x, mlp_miss_idx, _ = gather_miss_windows(x_mlp_win[:nW], full_hit)
        fresh_mlp = block.mlp(block.norm2(mlp_miss_x))
        mlp_windows = scatter_and_merge(ref_mlp_out, fresh_mlp, full_hit, mlp_miss_idx)

    # Window reverse + unshift for MLP
    mlp_2d = mlp_windows.view(-1, block.window_size[0], block.window_size[1], C)
    mlp_spatial = window_reverse(mlp_2d, block.window_size, Hp, Wp)
    mlp_spatial = mlp_spatial[:, :H, :W, :].contiguous()

    if has_shift:
        mlp_spatial = torch.roll(mlp_spatial, shifts=block.shift_size, dims=(1, 2))

    # MLP residual
    x = x + block.drop_path2(mlp_spatial)

    # ── 9. Update cache (block-level bulk) ──
    if num_hit == nW and full_hit.all():
        # All windows hit with MLP — share the entire block (COW, no copy)
        cache.share_block(reference_id, image_id, stage_idx, block_idx)
    else:
        # Some or all windows missed — store the full merged tensors as one block
        cache.put_block(
            image_id, stage_idx, block_idx,
            x_windows[:nW], attn_windows, mlp_windows,
        )

    return x
