"""
TritonCachedSwinTransformer: High-level wrapper using Triton kernels.

Same API as CachedSwinTransformer (prepare/forward/stats), but replaces
Python hook-based per-window branching with Triton-accelerated fused
operations. No hook registration — directly calls the Triton-based
cached forward for each block.

Key difference from hooks.py approach:
- hooks.py: monkey-patches block.forward(), checks each window in Python loop
  → ~840 Python calls per image, 4-6× slower than baseline
- This module: directly iterates blocks, one Triton kernel for similarity,
  torch.index_select for gather/scatter
  → ~0.1-0.3ms overhead per image, breakeven at ~20-30% hit rate
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import yaml

from swincache.cache import WindowCache
from swincache.hooks import compute_image_id
from swincache.triton_cached_forward import triton_cached_block_forward


class TritonCachedSwinTransformer(nn.Module):
    """
    Swin Transformer with Triton-accelerated window-level caching.

    Usage:
        model = TritonCachedSwinTransformer.from_pretrained()

        # First image: populates cache
        img1_id = model.prepare("img1", image1)
        out1 = model(image1)

        # Second image (similar): uses cache where possible
        img2_id = model.prepare("img2", image2, reference_id="img1")
        out2 = model(image2)

        print(model.last_pass_stats)
    """

    def __init__(
        self,
        swin_model: nn.Module,
        cache_config: Optional[dict] = None,
    ):
        super().__init__()
        self.swin = swin_model

        # Parse config
        cfg = cache_config or {}
        cache_cfg = cfg.get("cache", {})

        self.cache = WindowCache(
            max_images=cache_cfg.get("max_cached_images", 100),
            dtype=getattr(torch, cache_cfg.get("cache_dtype", "float32")),
        )

        # Determine which stages to cache (0-indexed internally)
        enabled = cache_cfg.get("enabled_stages", [1, 2, 3])
        self.cached_stages = [s - 1 for s in enabled]

        # Per-stage epsilons
        global_eps = cache_cfg.get("epsilon", {})
        self.stage_epsilons = {}
        for s in self.cached_stages:
            stage_key = f"stage_{s + 1}"
            self.stage_epsilons[s] = global_eps.get(stage_key, 0.01)

        # Global epsilon (most conservative)
        self.epsilon = min(self.stage_epsilons.values()) if self.stage_epsilons else 0.01

        # State for current forward pass
        self._current_image_id: str = ""
        self._current_reference_id: Optional[str] = None
        self._enabled: bool = True
        self._pass_stats: dict = {}

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "swin_tiny_patch4_window7_224",
        config_path: Optional[str] = None,
        **kwargs,
    ) -> "TritonCachedSwinTransformer":
        import timm

        swin_model = timm.create_model(model_name, pretrained=True, **kwargs)
        swin_model.eval()

        config = {}
        if config_path:
            with open(config_path) as f:
                config = yaml.safe_load(f)

        return cls(swin_model, cache_config=config)

    def prepare(
        self,
        image_id: str,
        image: torch.Tensor,
        reference_id: Optional[str] = None,
    ) -> str:
        if image.dim() == 3:
            image = image.unsqueeze(0)

        if image_id is None:
            image_id = compute_image_id(image)

        self._current_image_id = image_id
        self._current_reference_id = reference_id
        self._pass_stats = {}
        return image_id

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._enabled:
            return self.swin(x)

        # Reset per-pass stats
        stats = {
            "windows_checked": 0,
            "windows_hit": 0,
            "windows_missed": 0,
            "per_stage_checked": {},
            "per_stage_hit": {},
            "per_stage_missed": {},
        }

        # Run through Swin stages, replacing block.forward with Triton-cached version
        # for cached stages, and using original forward for non-cached stages.
        #
        # timm Swin-T structure:
        #   model.patch_embed -> model.layers[0..3] -> model.norm -> model.head
        #
        # Each model.layers[i] is a SwinTransformerStage containing:
        #   .blocks: nn.Sequential of SwinTransformerBlock
        #   .downsample: PatchMerging (or Identity for last stage)

        # 1. Patch embedding
        swin = self.swin
        x = swin.patch_embed(x)

        # 2. Iterate through stages
        # Note: timm SwinTransformerStage.forward() applies downsample FIRST,
        # then blocks. The downsample of stage i is the PatchMerging that
        # transitions from the previous resolution to this stage's resolution.
        for stage_idx, stage in enumerate(swin.layers):
            if stage_idx in self.cached_stages and self._enabled:
                # Apply downsample first (PatchMerging or Identity)
                x = stage.downsample(x)
                # Then use Triton-cached forward for each block in this stage
                for block_idx, block in enumerate(stage.blocks):
                    x = triton_cached_block_forward(
                        block=block,
                        x=x,
                        cache=self.cache,
                        image_id=self._current_image_id,
                        reference_id=self._current_reference_id,
                        stage_idx=stage_idx,
                        block_idx=block_idx,
                        epsilon=self.stage_epsilons.get(stage_idx, self.epsilon),
                        stats=stats,
                    )
            else:
                # Non-cached stage: run normally
                x = stage(x)

        # 3. Final norm + head
        x = swin.norm(x)
        x = swin.head(x)

        self._pass_stats = stats
        return x

    @property
    def last_pass_stats(self) -> dict:
        stats = self._pass_stats
        checked = stats.get("windows_checked", 0)
        hit = stats.get("windows_hit", 0)
        missed = stats.get("windows_missed", 0)

        per_stage = {}
        for s in sorted(stats.get("per_stage_checked", {}).keys()):
            s_checked = stats["per_stage_checked"].get(s, 0)
            s_hit = stats["per_stage_hit"].get(s, 0)
            per_stage[s] = {
                "checked": s_checked,
                "hit": s_hit,
                "hit_rate": s_hit / s_checked if s_checked > 0 else 0.0,
            }

        return {
            "windows_checked": checked,
            "windows_hit": hit,
            "windows_missed": missed,
            "hit_rate": hit / checked if checked > 0 else 0.0,
            "per_stage": per_stage,
        }

    @property
    def cache_stats(self) -> dict:
        return self.cache.stats()

    def enable_cache(self) -> None:
        self._enabled = True

    def disable_cache(self) -> None:
        self._enabled = False

    def clear_cache(self) -> None:
        self.cache.clear()

    def set_epsilon(self, epsilon: float, stage: Optional[int] = None) -> None:
        if stage is not None:
            self.stage_epsilons[stage] = epsilon
        else:
            for s in self.cached_stages:
                self.stage_epsilons[s] = epsilon
        self.epsilon = min(self.stage_epsilons.values())

    def __repr__(self) -> str:
        return (
            f"TritonCachedSwinTransformer(\n"
            f"  backend=triton,\n"
            f"  stages={[s+1 for s in self.cached_stages]},\n"
            f"  epsilons={self.stage_epsilons},\n"
            f"  cache={self.cache}\n"
            f")"
        )
