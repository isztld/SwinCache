"""
End-to-end tests: baseline vs cached Swin-T on controlled perturbations.

Verifies that cached outputs are within expected tolerance of baseline.
"""

import pytest
import torch

timm = pytest.importorskip("timm")


@pytest.fixture(scope="module")
def cached_model():
    from swincache.swin_cached import CachedSwinTransformer
    model = CachedSwinTransformer.from_pretrained()
    model.eval()
    return model


class TestEndToEnd:
    def test_identical_image_exact_match(self, cached_model):
        """Same image through cache should produce identical output."""
        img = torch.randn(1, 3, 224, 224)

        # Pass 1: populate
        cached_model.prepare("orig", img)
        with torch.no_grad():
            out1 = cached_model(img)

        # Pass 2: reuse
        cached_model.prepare("copy", img, reference_id="orig")
        with torch.no_grad():
            out2 = cached_model(img)

        assert torch.allclose(out1, out2, atol=1e-4)
        assert cached_model.last_pass_stats["hit_rate"] == pytest.approx(1.0)

    def test_small_noise_bounded_error(self, cached_model):
        """Small noise should produce small output differences."""
        cached_model.clear_cache()
        cached_model.set_epsilon(0.02)

        img = torch.randn(1, 3, 224, 224).clamp(0, 1)
        noise = torch.randn_like(img) * 0.01
        img_noisy = (img + noise).clamp(0, 1)

        # Baseline (no cache)
        cached_model.disable_cache()
        with torch.no_grad():
            out_baseline = cached_model(img_noisy)

        # Cached
        cached_model.enable_cache()
        cached_model.prepare("orig", img)
        with torch.no_grad():
            cached_model(img)

        cached_model.prepare("noisy", img_noisy, reference_id="orig")
        with torch.no_grad():
            out_cached = cached_model(img_noisy)

        # Relative error should be small
        rel_error = (out_cached - out_baseline).norm() / (out_baseline.norm() + 1e-8)
        assert rel_error.item() < 0.1, f"Relative error too large: {rel_error.item()}"

    def test_large_noise_low_hit_rate(self, cached_model):
        """Large perturbation should produce low hit rate."""
        cached_model.clear_cache()
        cached_model.set_epsilon(0.01)

        img = torch.randn(1, 3, 224, 224).clamp(0, 1)
        img_very_different = torch.randn(1, 3, 224, 224).clamp(0, 1)

        cached_model.prepare("orig", img)
        with torch.no_grad():
            cached_model(img)

        cached_model.prepare("diff", img_very_different, reference_id="orig")
        with torch.no_grad():
            cached_model(img_very_different)

        # Very different image should have low hit rate
        assert cached_model.last_pass_stats["hit_rate"] < 0.3

    def test_cache_stats_tracking(self, cached_model):
        """Verify stats are tracked correctly."""
        cached_model.clear_cache()

        img = torch.randn(1, 3, 224, 224)
        cached_model.prepare("img", img)
        with torch.no_grad():
            cached_model(img)

        stats = cached_model.cache_stats
        assert stats["num_images"] >= 1
        assert stats["num_entries"] > 0
        assert stats["memory_mb"] > 0
