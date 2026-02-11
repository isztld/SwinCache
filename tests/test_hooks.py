"""
Integration tests for Swin hook registration.

These tests require `timm` to be installed and will download
the Swin-T pretrained weights on first run.
"""

import pytest
import torch

# Skip all tests in this file if timm is not available
timm = pytest.importorskip("timm")


@pytest.fixture(scope="module")
def swin_model():
    """Load Swin-T once for all tests in this module."""
    model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True)
    model.eval()
    return model


class TestHookRegistration:
    def test_hooks_register_and_remove(self, swin_model):
        from swincache.cache import WindowCache
        from swincache.hooks import SwinCacheHookManager

        cache = WindowCache()
        manager = SwinCacheHookManager(swin_model, cache)
        manager.register_hooks()

        assert len(manager._original_forwards) > 0
        num_patched = len(manager._original_forwards)
        # Swin-T has 2+2+6 = 10 blocks in stages 1-3
        assert num_patched == 10

        manager.remove_hooks()
        assert len(manager._original_forwards) == 0

    def test_forward_pass_populates_cache(self, swin_model):
        from swincache.cache import WindowCache
        from swincache.hooks import SwinCacheHookManager

        cache = WindowCache()
        manager = SwinCacheHookManager(swin_model, cache)
        manager.register_hooks()

        img = torch.randn(1, 3, 224, 224)
        manager.set_current_image(img, image_id="test_img")

        with torch.no_grad():
            output = swin_model(img)

        assert output.shape == (1, 1000)  # ImageNet classification
        assert cache.num_entries > 0
        assert cache.num_images == 1

        stats = manager.get_pass_stats()
        assert stats["windows_checked"] > 0
        # No reference set, so all should be misses (populating cache)
        assert stats["windows_hit"] == 0

        manager.remove_hooks()

    def test_second_pass_with_same_image_hits_cache(self, swin_model):
        from swincache.cache import WindowCache
        from swincache.hooks import SwinCacheHookManager, HookConfig

        cache = WindowCache()
        config = HookConfig(epsilon=0.01)
        manager = SwinCacheHookManager(swin_model, cache, config=config)
        manager.register_hooks()

        img = torch.randn(1, 3, 224, 224)

        # Pass 1: populate cache
        manager.set_current_image(img, image_id="img1")
        with torch.no_grad():
            out1 = swin_model(img)

        # Pass 2: same image, use cache
        manager.set_current_image(img, image_id="img1_copy", reference_id="img1")
        with torch.no_grad():
            out2 = swin_model(img)

        stats = manager.get_pass_stats()
        assert stats["hit_rate"] == pytest.approx(1.0)
        # Outputs should be identical (exact same input)
        assert torch.allclose(out1, out2, atol=1e-5)

        manager.remove_hooks()
