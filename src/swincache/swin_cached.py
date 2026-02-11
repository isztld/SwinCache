"""
CachedSwinTransformer: High-level wrapper combining Swin-T with SwinCache.

This is the main entry point for using SwinCache. It wraps a timm Swin model,
sets up the cache, hooks, and provides a clean API for cached inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import yaml

from swincache.cache import WindowCache
from swincache.correction import CorrectionBank, build_correction_bank_for_swin_t
from swincache.hooks import HookConfig, SwinCacheHookManager


class CachedSwinTransformer(nn.Module):
    """
    Swin Transformer with window-level activation caching.

    Usage:
        model = CachedSwinTransformer.from_pretrained()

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
        epsilon_cfg = cache_cfg.get("epsilon", {})

        self.cache = WindowCache(
            max_images=cache_cfg.get("max_cached_images", 100),
            dtype=getattr(
                torch, cache_cfg.get("cache_dtype", "float32")
            ),
        )

        # Determine which stages to cache (0-indexed internally)
        enabled = cache_cfg.get("enabled_stages", [1, 2, 3])
        self.cached_stages = [s - 1 for s in enabled]  # Convert to 0-indexed

        # Per-stage epsilons (use stage-specific or fallback to global)
        global_eps = cache_cfg.get("epsilon", {})
        self.stage_epsilons = {}
        for s in self.cached_stages:
            stage_key = f"stage_{s + 1}"
            self.stage_epsilons[s] = global_eps.get(stage_key, 0.01)

        # Hook config (uses the most conservative epsilon)
        hook_cfg = HookConfig(
            epsilon=min(self.stage_epsilons.values()) if self.stage_epsilons else 0.01,
            metric=cfg.get("similarity", {}).get("metric", "frobenius"),
            use_correction=cache_cfg.get("use_correction", False),
            enabled=True,
        )

        # Optional correction bank
        correction_bank = None
        if hook_cfg.use_correction:
            correction_bank = build_correction_bank_for_swin_t()
            correction_path = cfg.get("correction", {}).get("checkpoint")
            if correction_path and Path(correction_path).exists():
                correction_bank.load_state_dict(
                    torch.load(correction_path, map_location="cpu")
                )

        # Set up hook manager
        self.hook_manager = SwinCacheHookManager(
            model=self.swin,
            cache=self.cache,
            config=hook_cfg,
            correction_bank=correction_bank,
            cached_stages=self.cached_stages,
        )
        self.hook_manager.register_hooks()

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "swin_tiny_patch4_window7_224",
        config_path: Optional[str] = None,
        **kwargs,
    ) -> "CachedSwinTransformer":
        """
        Create a CachedSwinTransformer from a pretrained timm model.

        Args:
            model_name: timm model identifier
            config_path: Path to YAML config file
        """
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
        """
        Prepare for a forward pass. Call before model(image).

        Args:
            image_id: Unique identifier for this image
            image: Image tensor (B, C, H, W) or (C, H, W)
            reference_id: ID of cached image to compare against

        Returns:
            The image_id used
        """
        return self.hook_manager.set_current_image(
            image, image_id=image_id, reference_id=reference_id
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the cached Swin Transformer."""
        return self.swin(x)

    @property
    def last_pass_stats(self) -> dict:
        """Stats from the most recent forward pass."""
        return self.hook_manager.get_pass_stats()

    @property
    def cache_stats(self) -> dict:
        """Overall cache stats."""
        return self.cache.stats()

    def enable_cache(self) -> None:
        self.hook_manager.config.enabled = True

    def disable_cache(self) -> None:
        self.hook_manager.config.enabled = False

    def clear_cache(self) -> None:
        self.cache.clear()

    def set_epsilon(self, epsilon: float, stage: Optional[int] = None) -> None:
        """Update epsilon threshold. If stage is None, update all."""
        if stage is not None:
            self.stage_epsilons[stage] = epsilon
        else:
            for s in self.cached_stages:
                self.stage_epsilons[s] = epsilon
        # Update hook config with most conservative
        self.hook_manager.config.epsilon = min(self.stage_epsilons.values())

    def __repr__(self) -> str:
        return (
            f"CachedSwinTransformer(\n"
            f"  stages={[s+1 for s in self.cached_stages]},\n"
            f"  epsilons={self.stage_epsilons},\n"
            f"  cache={self.cache}\n"
            f")"
        )
