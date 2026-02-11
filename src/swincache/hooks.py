"""
PyTorch monkey-patch hooks to intercept Swin Transformer window computations.

These hooks replace SwinTransformerBlock.forward() to:
1. Check window inputs against cached references
2. On hit: skip BOTH attention AND MLP for that window (actual FLOP savings)
3. On miss: compute normally and cache the results

The monkey-patch approach replaces the forward method of each block,
allowing us to skip computation entirely for cache-hit windows.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.swin_transformer import window_partition, window_reverse

from swincache.cache import WindowCache
from swincache.correction import CorrectionBank
from swincache.similarity import compute_window_delta


@dataclass
class HookConfig:
    """Configuration for cache hooks."""

    epsilon: float = 0.01
    metric: str = "frobenius"
    use_correction: bool = False
    enabled: bool = True


@dataclass
class HookState:
    """Mutable state shared across hooks during a forward pass."""

    current_image_id: str = ""
    current_reference_id: Optional[str] = None  # image to compare against
    stage_idx: int = 0
    block_idx: int = 0
    window_size: int = 7
    # Per-forward-pass stats
    windows_checked: int = 0
    windows_hit: int = 0
    windows_missed: int = 0
    # Per-stage stats (stage_idx -> count)
    per_stage_checked: dict[int, int] = None
    per_stage_hit: dict[int, int] = None
    per_stage_missed: dict[int, int] = None

    def __post_init__(self):
        if self.per_stage_checked is None:
            self.per_stage_checked = {}
        if self.per_stage_hit is None:
            self.per_stage_hit = {}
        if self.per_stage_missed is None:
            self.per_stage_missed = {}

    def reset_pass_stats(self):
        self.windows_checked = 0
        self.windows_hit = 0
        self.windows_missed = 0
        self.per_stage_checked.clear()
        self.per_stage_hit.clear()
        self.per_stage_missed.clear()

    @property
    def pass_hit_rate(self) -> float:
        if self.windows_checked == 0:
            return 0.0
        return self.windows_hit / self.windows_checked


def compute_image_id(image_tensor: torch.Tensor) -> str:
    """
    Compute a content-based ID for an image tensor.
    Uses a hash of downsampled pixel values for efficiency.
    """
    # Downsample to 32x32 for fast hashing
    small = torch.nn.functional.adaptive_avg_pool2d(image_tensor, (32, 32))
    # Quantize to uint8 range and hash
    quantized = (small * 255).byte().cpu().numpy().tobytes()
    return hashlib.md5(quantized).hexdigest()[:16]


class SwinCacheHookManager:
    """
    Manages monkey-patched forward methods on Swin Transformer blocks.

    Replaces SwinTransformerBlock.forward() to skip both attention and MLP
    for cache-hit windows, providing actual FLOP savings.

    Usage:
        model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True)
        cache = WindowCache()
        manager = SwinCacheHookManager(model, cache)
        manager.register_hooks()

        # Set current image before forward pass
        manager.set_current_image(image_tensor, reference_image_id="prev_img")
        output = model(image_tensor)
        print(manager.state.pass_hit_rate)
    """

    def __init__(
        self,
        model: nn.Module,
        cache: WindowCache,
        config: Optional[HookConfig] = None,
        correction_bank: Optional[CorrectionBank] = None,
        cached_stages: Optional[list[int]] = None,
    ):
        self.model = model
        self.cache = cache
        self.config = config or HookConfig()
        self.correction_bank = correction_bank
        self.cached_stages = cached_stages or [0, 1, 2]  # stages 1-3 (0-indexed)
        self.state = HookState()
        self._original_forwards: dict[tuple[int, int], Callable] = {}

    def register_hooks(self) -> None:
        """
        Monkey-patch forward() on all SwinTransformerBlock modules in cached stages.

        Expected model structure (timm >= 1.0):
            model.layers[stage_idx].blocks[block_idx]  -> SwinTransformerBlock
        """
        self.remove_hooks()  # Clear any existing patches

        for stage_idx, stage in enumerate(self.model.layers):
            if stage_idx not in self.cached_stages:
                continue

            for block_idx, block in enumerate(stage.blocks):
                self._original_forwards[(stage_idx, block_idx)] = block.forward
                block.forward = self._make_cached_forward(
                    block, stage_idx, block_idx
                )

    def _make_cached_forward(
        self, block: nn.Module, stage_idx: int, block_idx: int
    ) -> Callable:
        """
        Create a monkey-patched forward for a SwinTransformerBlock.

        The patched forward follows the same structure as timm's original but
        intercepts at two points to skip attention and MLP for cache-hit windows.
        """
        manager = self

        def cached_forward(x: torch.Tensor) -> torch.Tensor:
            if not manager.config.enabled:
                return manager._original_forwards[(stage_idx, block_idx)](x)

            state = manager.state
            B, H, W, C = x.shape

            # === NORM1 ===
            x_normed = block.norm1(x)

            # === CYCLIC SHIFT (if SW-MSA) ===
            has_shift = any(block.shift_size)
            if has_shift:
                shifted_x = torch.roll(
                    x_normed,
                    shifts=(-block.shift_size[0], -block.shift_size[1]),
                    dims=(1, 2),
                )
            else:
                shifted_x = x_normed

            # === PAD for resolution not divisible by window size ===
            pad_h = (block.window_size[0] - H % block.window_size[0]) % block.window_size[0]
            pad_w = (block.window_size[1] - W % block.window_size[1]) % block.window_size[1]
            if pad_h > 0 or pad_w > 0:
                shifted_x = F.pad(shifted_x, (0, 0, 0, pad_w, 0, pad_h))
            _, Hp, Wp, _ = shifted_x.shape

            # === WINDOW PARTITION ===
            x_windows = window_partition(shifted_x, block.window_size)
            x_windows = x_windows.view(-1, block.window_area, C)  # (nW*B, M*M, C)
            nW = x_windows.shape[0] // B

            # === CACHE CHECK ===
            hit_mask = torch.zeros(nW, dtype=torch.bool, device=x.device)
            correction_mask = torch.zeros(nW, dtype=torch.bool, device=x.device)
            mlp_cached_mask = torch.zeros(nW, dtype=torch.bool, device=x.device)
            cached_attn_out: dict[int, torch.Tensor] = {}
            cached_mlp_out: dict[int, torch.Tensor] = {}

            ref_id = state.current_reference_id
            if ref_id is not None:
                for w in range(nW):
                    state.windows_checked += 1
                    state.per_stage_checked[stage_idx] = state.per_stage_checked.get(stage_idx, 0) + 1
                    ref = manager.cache.get(ref_id, stage_idx, block_idx, w)
                    if ref is None:
                        state.windows_missed += 1
                        state.per_stage_missed[stage_idx] = state.per_stage_missed.get(stage_idx, 0) + 1
                        continue

                    delta = compute_window_delta(
                        x_windows[w].unsqueeze(0),
                        ref.input_patches.unsqueeze(0).to(x.device),
                        normalize=True,
                    )
                    if delta.item() >= manager.config.epsilon:
                        state.windows_missed += 1
                        state.per_stage_missed[stage_idx] = state.per_stage_missed.get(stage_idx, 0) + 1
                        continue

                    # Cache hit
                    state.windows_hit += 1
                    state.per_stage_hit[stage_idx] = state.per_stage_hit.get(stage_idx, 0) + 1
                    hit_mask[w] = True

                    attn_out = ref.output_activations.to(x.device)

                    # Apply correction if enabled
                    if (
                        manager.config.use_correction
                        and manager.correction_bank is not None
                    ):
                        input_delta = x_windows[w] - ref.input_patches.to(x.device)
                        attn_out = manager.correction_bank(
                            stage_idx, block_idx, attn_out, input_delta
                        )
                        correction_mask[w] = True

                    cached_attn_out[w] = attn_out

                    # Cache MLP output for full hits (no correction)
                    if ref.mlp_output is not None and not correction_mask[w]:
                        cached_mlp_out[w] = ref.mlp_output.to(x.device)
                        mlp_cached_mask[w] = True
            else:
                # No reference — all windows are misses (populating cache)
                for w in range(nW):
                    state.windows_checked += 1
                    state.windows_missed += 1
                    state.per_stage_checked[stage_idx] = state.per_stage_checked.get(stage_idx, 0) + 1
                    state.per_stage_missed[stage_idx] = state.per_stage_missed.get(stage_idx, 0) + 1

            # === SELECTIVE ATTENTION ===
            miss_indices = (~hit_mask).nonzero(as_tuple=True)[0]
            hit_indices = hit_mask.nonzero(as_tuple=True)[0]

            if miss_indices.numel() == nW:
                # All misses — run full attention
                if getattr(block, "dynamic_mask", False):
                    attn_mask = block.get_attn_mask(shifted_x)
                else:
                    attn_mask = block.attn_mask
                attn_windows = block.attn(x_windows, mask=attn_mask)
            elif miss_indices.numel() == 0:
                # All hits — assemble from cache
                attn_windows = torch.empty_like(x_windows)
                for w in range(nW):
                    attn_windows[w] = cached_attn_out[w]
            else:
                # Mixed — selective attention on miss windows only
                attn_windows = torch.empty_like(x_windows)

                # Fill hits from cache
                for w in hit_indices.tolist():
                    attn_windows[w] = cached_attn_out[w]

                # Compute attention for misses only
                miss_x = x_windows[miss_indices]
                if block.attn_mask is not None:
                    miss_mask = block.attn_mask[miss_indices]
                else:
                    miss_mask = None
                attn_windows[miss_indices] = block.attn(miss_x, mask=miss_mask)

            # === WINDOW REVERSE + UNPAD + UNSHIFT ===
            attn_2d = attn_windows.view(
                -1, block.window_size[0], block.window_size[1], C
            )
            shifted_out = window_reverse(attn_2d, block.window_size, Hp, Wp)
            shifted_out = shifted_out[:, :H, :W, :].contiguous()

            if has_shift:
                attn_spatial = torch.roll(
                    shifted_out, shifts=block.shift_size, dims=(1, 2)
                )
            else:
                attn_spatial = shifted_out

            # Attention residual
            x = x + block.drop_path1(attn_spatial)

            # === MLP PATH (window-based for selective skip) ===
            # Full hit = attention hit + no correction + MLP cached
            full_hit = hit_mask & ~correction_mask & mlp_cached_mask
            needs_mlp = ~full_hit  # misses + corrected hits + uncached MLP

            # Partition x (after attn residual) into windows using same shift
            if has_shift:
                x_for_mlp = torch.roll(
                    x,
                    shifts=(-block.shift_size[0], -block.shift_size[1]),
                    dims=(1, 2),
                )
            else:
                x_for_mlp = x
            if pad_h > 0 or pad_w > 0:
                x_for_mlp = F.pad(x_for_mlp, (0, 0, 0, pad_w, 0, pad_h))

            x_mlp_win = window_partition(x_for_mlp, block.window_size)
            x_mlp_win = x_mlp_win.view(-1, block.window_area, C)

            mlp_windows = torch.empty_like(x_mlp_win)

            # Fill cached MLP for full hits
            if full_hit.any():
                for w in full_hit.nonzero(as_tuple=True)[0].tolist():
                    mlp_windows[w] = cached_mlp_out[w]

            # Compute MLP for windows that need it
            if needs_mlp.any():
                mlp_need_idx = needs_mlp.nonzero(as_tuple=True)[0]
                miss_x_mlp = x_mlp_win[mlp_need_idx]
                mlp_windows[mlp_need_idx] = block.mlp(block.norm2(miss_x_mlp))

            # Window reverse + unshift for MLP output
            mlp_2d = mlp_windows.view(
                -1, block.window_size[0], block.window_size[1], C
            )
            mlp_spatial = window_reverse(mlp_2d, block.window_size, Hp, Wp)
            mlp_spatial = mlp_spatial[:, :H, :W, :].contiguous()

            if has_shift:
                mlp_spatial = torch.roll(
                    mlp_spatial, shifts=block.shift_size, dims=(1, 2)
                )

            # MLP residual
            x = x + block.drop_path2(mlp_spatial)

            # === UPDATE CACHE ===
            img_id = state.current_image_id
            for w in range(nW):
                if full_hit[w]:
                    # Full hit — share existing cache entry (COW)
                    manager.cache.share(
                        ref_id, img_id, stage_idx, block_idx, w
                    )
                else:
                    # Miss or partial hit — store fresh outputs
                    manager.cache.put(
                        img_id,
                        stage_idx,
                        block_idx,
                        w,
                        x_windows[w],
                        attn_windows[w],
                        mlp_windows[w],
                    )

            return x

        return cached_forward

    def set_current_image(
        self,
        image: torch.Tensor,
        image_id: Optional[str] = None,
        reference_id: Optional[str] = None,
    ) -> str:
        """
        Set the current image being processed. Call before model.forward().

        Args:
            image: Input image tensor (B, C, H, W) or (C, H, W)
            image_id: Optional explicit ID (auto-computed from content if None)
            reference_id: ID of a previously cached image to compare against

        Returns:
            The image_id used
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)

        if image_id is None:
            image_id = compute_image_id(image)

        self.state.current_image_id = image_id
        self.state.current_reference_id = reference_id
        self.state.reset_pass_stats()
        return image_id

    def remove_hooks(self) -> None:
        """Restore all original forward methods."""
        for (stage_idx, block_idx), orig in self._original_forwards.items():
            self.model.layers[stage_idx].blocks[block_idx].forward = orig
        self._original_forwards.clear()

    def get_pass_stats(self) -> dict:
        """Get stats from the most recent forward pass."""
        per_stage = {}
        all_stages = set(self.state.per_stage_checked.keys())
        for s in sorted(all_stages):
            checked = self.state.per_stage_checked.get(s, 0)
            hit = self.state.per_stage_hit.get(s, 0)
            per_stage[s] = {
                "checked": checked,
                "hit": hit,
                "hit_rate": hit / checked if checked > 0 else 0.0,
            }
        return {
            "windows_checked": self.state.windows_checked,
            "windows_hit": self.state.windows_hit,
            "windows_missed": self.state.windows_missed,
            "hit_rate": self.state.pass_hit_rate,
            "per_stage": per_stage,
        }

    def __del__(self):
        self.remove_hooks()
