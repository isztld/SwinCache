"""
WindowCache: Paged activation cache with copy-on-write semantics.

The cache stores per-window input patches and output activations for Swin
Transformer blocks. Cache entries are keyed by (image_id, stage, block, window_idx).

Copy-on-write: multiple images can share the same physical tensor block.
On cache miss (invalidation), only the affected image's entry is updated;
other images sharing the block remain unchanged.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class CacheEntry:
    """A single cached window's data."""

    input_patches: torch.Tensor  # (M*M, C) — the window input that produced this cache
    output_activations: torch.Tensor  # (M*M, C) — the cached attention output
    mlp_output: Optional[torch.Tensor] = None  # (M*M, C) — the cached MLP output
    ref_count: int = 1  # COW reference counting

    @property
    def device(self) -> torch.device:
        return self.output_activations.device

    def memory_bytes(self) -> int:
        total = (
            self.input_patches.element_size() * self.input_patches.nelement()
            + self.output_activations.element_size()
            * self.output_activations.nelement()
        )
        if self.mlp_output is not None:
            total += self.mlp_output.element_size() * self.mlp_output.nelement()
        return total


@dataclass
class BlockCacheEntry:
    """All windows for a single (image, stage, block) as pre-stacked GPU tensors.

    This avoids per-window dict lookups and lock acquisitions — one entry
    replaces nW individual CacheEntry objects for the Triton backend.
    """

    input_patches: torch.Tensor       # (nW, M*M, C)
    output_activations: torch.Tensor  # (nW, M*M, C)
    mlp_output: Optional[torch.Tensor] = None  # (nW, M*M, C)
    num_windows: int = 0
    ref_count: int = 1

    @property
    def device(self) -> torch.device:
        return self.output_activations.device

    def memory_bytes(self) -> int:
        total = (
            self.input_patches.element_size() * self.input_patches.nelement()
            + self.output_activations.element_size()
            * self.output_activations.nelement()
        )
        if self.mlp_output is not None:
            total += self.mlp_output.element_size() * self.mlp_output.nelement()
        return total


# Type alias for cache keys
CacheKey = tuple[str, int, int, int]  # (image_id, stage, block, window_idx)
BlockCacheKey = tuple[str, int, int]  # (image_id, stage, block)


class WindowCache:
    """
    Paged window activation cache with COW semantics.

    Usage:
        cache = WindowCache(max_images=100)

        # Check for hit
        entry = cache.get(image_id, stage, block, window_idx)
        if entry is not None:
            # Use entry.output_activations
            ...

        # Store new entry
        cache.put(image_id, stage, block, window_idx, input_patches, output_activations)

        # Share a block from another image (COW)
        cache.share(source_image_id, target_image_id, stage, block, window_idx)
    """

    def __init__(
        self,
        max_images: int = 100,
        dtype: torch.dtype = torch.float32,
    ):
        self.max_images = max_images
        self.dtype = dtype

        # Main storage: CacheKey -> CacheEntry (per-window, used by hooks backend)
        self._entries: dict[CacheKey, CacheEntry] = {}

        # Block-level storage: BlockCacheKey -> BlockCacheEntry (used by Triton backend)
        self._block_entries: dict[BlockCacheKey, BlockCacheEntry] = {}

        # LRU tracking per image
        self._image_order: OrderedDict[str, None] = OrderedDict()

        # Stats
        self._hits = 0
        self._misses = 0
        self._total_queries = 0

        # Thread safety for concurrent access
        self._lock = threading.Lock()

    def _make_key(
        self, image_id: str, stage: int, block: int, window_idx: int
    ) -> CacheKey:
        return (image_id, stage, block, window_idx)

    def get(
        self, image_id: str, stage: int, block: int, window_idx: int
    ) -> Optional[CacheEntry]:
        """
        Retrieve a cached entry. Returns None on miss.
        """
        key = self._make_key(image_id, stage, block, window_idx)
        with self._lock:
            self._total_queries += 1
            entry = self._entries.get(key)
            if entry is not None:
                self._hits += 1
                # Touch for LRU
                if image_id in self._image_order:
                    self._image_order.move_to_end(image_id)
                return entry
            else:
                self._misses += 1
                return None

    def put(
        self,
        image_id: str,
        stage: int,
        block: int,
        window_idx: int,
        input_patches: torch.Tensor,
        output_activations: torch.Tensor,
        mlp_output: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Store or update a cache entry. Handles COW: if an existing entry
        is shared (ref_count > 1), we decrement its ref and create a new one.
        """
        key = self._make_key(image_id, stage, block, window_idx)
        with self._lock:
            # Handle COW: decrement old entry's ref if shared
            old_entry = self._entries.get(key)
            if old_entry is not None and old_entry.ref_count > 1:
                old_entry.ref_count -= 1

            # Create new entry
            self._entries[key] = CacheEntry(
                input_patches=input_patches.detach().to(self.dtype),
                output_activations=output_activations.detach().to(self.dtype),
                mlp_output=mlp_output.detach().to(self.dtype) if mlp_output is not None else None,
                ref_count=1,
            )

            # Track image and enforce LRU
            self._image_order[image_id] = None
            self._image_order.move_to_end(image_id)
            self._evict_if_needed()

    def share(
        self,
        source_image_id: str,
        target_image_id: str,
        stage: int,
        block: int,
        window_idx: int,
    ) -> bool:
        """
        Make target_image share source_image's block (COW).
        Returns True if the source entry exists and was shared.
        """
        source_key = self._make_key(source_image_id, stage, block, window_idx)
        target_key = self._make_key(target_image_id, stage, block, window_idx)
        with self._lock:
            source_entry = self._entries.get(source_key)
            if source_entry is None:
                return False
            # Point target to same entry, bump ref count
            self._entries[target_key] = source_entry
            source_entry.ref_count += 1
            self._image_order[target_image_id] = None
            self._image_order.move_to_end(target_image_id)
            return True

    # ── Block-level bulk API (Triton backend) ─────────────────

    def get_block(
        self, image_id: str, stage: int, block: int
    ) -> Optional[BlockCacheEntry]:
        """
        Retrieve a block-level cache entry (all windows at once).
        Single dict lookup + lock acquisition instead of nW individual gets.
        """
        key: BlockCacheKey = (image_id, stage, block)
        with self._lock:
            self._total_queries += 1
            entry = self._block_entries.get(key)
            if entry is not None:
                self._hits += 1
                if image_id in self._image_order:
                    self._image_order.move_to_end(image_id)
                return entry
            else:
                self._misses += 1
                return None

    def put_block(
        self,
        image_id: str,
        stage: int,
        block: int,
        input_patches: torch.Tensor,
        output_activations: torch.Tensor,
        mlp_output: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Store all windows for a (image, stage, block) as a single stacked entry.
        Replaces nW individual put() calls with one dict write.
        """
        key: BlockCacheKey = (image_id, stage, block)
        with self._lock:
            old_entry = self._block_entries.get(key)
            if old_entry is not None and old_entry.ref_count > 1:
                old_entry.ref_count -= 1

            nW = input_patches.shape[0]
            self._block_entries[key] = BlockCacheEntry(
                input_patches=input_patches.detach().to(self.dtype),
                output_activations=output_activations.detach().to(self.dtype),
                mlp_output=mlp_output.detach().to(self.dtype) if mlp_output is not None else None,
                num_windows=nW,
                ref_count=1,
            )

            self._image_order[image_id] = None
            self._image_order.move_to_end(image_id)
            self._evict_if_needed()

    def share_block(
        self,
        source_image_id: str,
        target_image_id: str,
        stage: int,
        block: int,
    ) -> bool:
        """
        Make target_image share source_image's block entry (COW).
        Single operation instead of nW individual share() calls.
        """
        source_key: BlockCacheKey = (source_image_id, stage, block)
        target_key: BlockCacheKey = (target_image_id, stage, block)
        with self._lock:
            source_entry = self._block_entries.get(source_key)
            if source_entry is None:
                return False
            self._block_entries[target_key] = source_entry
            source_entry.ref_count += 1
            self._image_order[target_image_id] = None
            self._image_order.move_to_end(target_image_id)
            return True

    def invalidate_image(self, image_id: str) -> int:
        """
        Remove all entries for an image. Decrements ref counts (COW-safe).
        Returns number of entries removed.
        """
        removed = 0
        with self._lock:
            # Per-window entries
            keys_to_remove = [k for k in self._entries if k[0] == image_id]
            for key in keys_to_remove:
                entry = self._entries[key]
                entry.ref_count -= 1
                del self._entries[key]
                removed += 1
            # Block-level entries
            block_keys = [k for k in self._block_entries if k[0] == image_id]
            for key in block_keys:
                entry = self._block_entries[key]
                entry.ref_count -= 1
                del self._block_entries[key]
                removed += 1
            self._image_order.pop(image_id, None)
        return removed

    def _evict_if_needed(self) -> None:
        """Evict oldest images if cache exceeds max_images."""
        while len(self._image_order) > self.max_images:
            oldest_image, _ = self._image_order.popitem(last=False)
            # Remove per-window entries
            keys_to_remove = [k for k in self._entries if k[0] == oldest_image]
            for key in keys_to_remove:
                entry = self._entries[key]
                entry.ref_count -= 1
                del self._entries[key]
            # Remove block-level entries
            block_keys = [k for k in self._block_entries if k[0] == oldest_image]
            for key in block_keys:
                entry = self._block_entries[key]
                entry.ref_count -= 1
                del self._block_entries[key]

    # ── Stats ──────────────────────────────────────────────────

    @property
    def hit_rate(self) -> float:
        if self._total_queries == 0:
            return 0.0
        return self._hits / self._total_queries

    @property
    def num_entries(self) -> int:
        return len(self._entries) + len(self._block_entries)

    @property
    def num_images(self) -> int:
        return len(self._image_order)

    def memory_bytes(self) -> int:
        """Total memory used by cached tensors (accounts for COW sharing)."""
        # Use id() to avoid double-counting shared entries
        seen_ids: set[int] = set()
        total = 0
        for entry in self._entries.values():
            eid = id(entry)
            if eid not in seen_ids:
                seen_ids.add(eid)
                total += entry.memory_bytes()
        for entry in self._block_entries.values():
            eid = id(entry)
            if eid not in seen_ids:
                seen_ids.add(eid)
                total += entry.memory_bytes()
        return total

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024 * 1024)

    def reset_stats(self) -> None:
        self._hits = 0
        self._misses = 0
        self._total_queries = 0

    def clear(self) -> None:
        """Remove all entries."""
        with self._lock:
            self._entries.clear()
            self._block_entries.clear()
            self._image_order.clear()
        self.reset_stats()

    def stats(self) -> dict:
        return {
            "total_queries": self._total_queries,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
            "num_entries": self.num_entries,
            "num_images": self.num_images,
            "memory_mb": self.memory_mb(),
        }

    def __repr__(self) -> str:
        return (
            f"WindowCache(images={self.num_images}/{self.max_images}, "
            f"entries={self.num_entries}, "
            f"hit_rate={self.hit_rate:.2%}, "
            f"memory={self.memory_mb():.1f}MB)"
        )
