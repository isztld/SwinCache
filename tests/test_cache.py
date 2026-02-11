"""Unit tests for WindowCache."""

import torch
import pytest
from swincache.cache import WindowCache


@pytest.fixture
def cache():
    return WindowCache(max_images=5)


def make_tensor(M=7, C=96, seed=0):
    torch.manual_seed(seed)
    return torch.randn(M * M, C)


class TestWindowCache:
    def test_put_and_get(self, cache):
        inp = make_tensor()
        out = make_tensor(seed=1)
        mlp = make_tensor(seed=2)
        cache.put("img1", 0, 0, 0, inp, out, mlp)

        entry = cache.get("img1", 0, 0, 0)
        assert entry is not None
        assert torch.allclose(entry.input_patches, inp)
        assert torch.allclose(entry.output_activations, out)
        assert entry.mlp_output is not None
        assert torch.allclose(entry.mlp_output, mlp)

    def test_miss_returns_none(self, cache):
        assert cache.get("nonexistent", 0, 0, 0) is None

    def test_hit_rate(self, cache):
        cache.put("img1", 0, 0, 0, make_tensor(), make_tensor(seed=1))
        cache.get("img1", 0, 0, 0)  # hit
        cache.get("img1", 0, 0, 1)  # miss
        cache.get("img1", 0, 0, 0)  # hit
        assert cache.hit_rate == pytest.approx(2 / 3)

    def test_cow_sharing(self, cache):
        inp = make_tensor()
        out = make_tensor(seed=1)
        cache.put("img1", 0, 0, 0, inp, out)
        assert cache.share("img1", "img2", 0, 0, 0) is True
        e1 = cache.get("img1", 0, 0, 0)
        e2 = cache.get("img2", 0, 0, 0)
        assert e1 is e2
        assert e1.ref_count == 2

    def test_cow_invalidation(self, cache):
        cache.put("img1", 0, 0, 0, make_tensor(), make_tensor(seed=1))
        cache.share("img1", "img2", 0, 0, 0)
        new_out = make_tensor(seed=99)
        cache.put("img2", 0, 0, 0, make_tensor(seed=2), new_out)
        e1 = cache.get("img1", 0, 0, 0)
        e2 = cache.get("img2", 0, 0, 0)
        assert e1 is not e2
        assert not torch.allclose(e1.output_activations, e2.output_activations)

    def test_lru_eviction(self):
        cache = WindowCache(max_images=3)
        for i in range(5):
            cache.put(f"img{i}", 0, 0, 0, make_tensor(seed=i), make_tensor(seed=i + 100))
        assert cache.get("img0", 0, 0, 0) is None
        assert cache.get("img1", 0, 0, 0) is None
        assert cache.get("img2", 0, 0, 0) is not None

    def test_invalidate_image(self, cache):
        for w in range(4):
            cache.put("img1", 0, 0, w, make_tensor(seed=w), make_tensor(seed=w + 10))
        removed = cache.invalidate_image("img1")
        assert removed == 4

    def test_memory_accounting(self, cache):
        cache.put("img1", 0, 0, 0, make_tensor(), make_tensor(seed=1), make_tensor(seed=2))
        # 3 tensors: input_patches + output_activations + mlp_output
        assert cache.memory_bytes() == 3 * 49 * 96 * 4

    def test_memory_accounting_no_mlp(self, cache):
        cache.put("img1", 0, 0, 0, make_tensor(), make_tensor(seed=1))
        # 2 tensors: input_patches + output_activations (no mlp_output)
        assert cache.memory_bytes() == 2 * 49 * 96 * 4

    def test_clear(self, cache):
        cache.put("img1", 0, 0, 0, make_tensor(), make_tensor(seed=1))
        cache.clear()
        assert cache.num_entries == 0
        assert cache.num_images == 0
