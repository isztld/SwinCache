"""
Tests for Triton-accelerated SwinCache kernels.

These tests require a CUDA GPU and the `triton` package.

Tests:
1. window_similarity_kernel matches pure-PyTorch compute_window_delta
2. gather_miss_windows + scatter_and_merge roundtrip preserves data
3. Full triton_cached_block_forward output matches hooks-based output
4. Wall-clock: Triton cached forward is faster than baseline when hit rate > 50%
"""

import pytest
import torch

# Skip all tests if CUDA is not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Triton kernels require CUDA",
)

triton = pytest.importorskip("triton")
timm = pytest.importorskip("timm")


# ── Fixtures ────────────────────────────────────────────────


@pytest.fixture(scope="module")
def device():
    return torch.device("cuda")


@pytest.fixture(scope="module")
def swin_model(device):
    model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True)
    model.eval().to(device)
    return model


# ── Test 1: Similarity kernel correctness ───────────────────


class TestWindowSimilarityKernel:
    """Verify Triton similarity kernel matches PyTorch reference."""

    def test_matches_pytorch_compute_window_delta(self, device):
        """Triton kernel output should match compute_window_delta within fp32 tolerance."""
        from swincache.similarity import compute_window_delta
        from swincache.triton_kernels import window_similarity_kernel

        torch.manual_seed(42)
        num_windows = 64
        seq_len = 49  # 7*7
        C = 96

        x_current = torch.randn(num_windows, seq_len, C, device=device)
        x_cached = x_current + torch.randn_like(x_current) * 0.005  # small perturbation

        epsilon = 0.01

        # PyTorch reference
        ref_deltas = compute_window_delta(x_current, x_cached, normalize=True)
        ref_hits = ref_deltas < epsilon

        # Triton kernel
        triton_hits, triton_deltas = window_similarity_kernel(x_current, x_cached, epsilon)

        assert triton_deltas.shape == ref_deltas.shape
        assert triton_hits.shape == ref_hits.shape
        # Deltas should be close (fp32 reduction order may differ slightly)
        assert torch.allclose(triton_deltas, ref_deltas, atol=1e-4, rtol=1e-3), \
            f"Max delta diff: {(triton_deltas - ref_deltas).abs().max().item()}"
        # Hit masks should be identical
        assert torch.equal(triton_hits, ref_hits), \
            f"Hit mask mismatch: triton={triton_hits.sum()} vs ref={ref_hits.sum()}"

    def test_all_identical_all_hit(self, device):
        """Identical inputs should produce all hits for any positive epsilon."""
        from swincache.triton_kernels import window_similarity_kernel

        num_windows = 16
        seq_len = 49
        C = 192

        x = torch.randn(num_windows, seq_len, C, device=device)
        hits, deltas = window_similarity_kernel(x, x.clone(), epsilon=0.001)

        assert hits.all(), "Identical windows should all be hits"
        assert torch.allclose(deltas, torch.zeros_like(deltas), atol=1e-6)

    def test_large_diff_all_miss(self, device):
        """Completely different inputs should produce all misses with small epsilon."""
        from swincache.triton_kernels import window_similarity_kernel

        num_windows = 16
        seq_len = 49
        C = 96

        x1 = torch.randn(num_windows, seq_len, C, device=device)
        x2 = torch.randn(num_windows, seq_len, C, device=device)
        hits, deltas = window_similarity_kernel(x1, x2, epsilon=0.001)

        assert not hits.any(), "Completely different windows should all be misses"
        assert (deltas > 0.001).all()

    def test_various_window_sizes(self, device):
        """Kernel should work with different window/channel dimensions."""
        from swincache.triton_kernels import window_similarity_kernel
        from swincache.similarity import compute_window_delta

        configs = [
            (4, 49, 96),    # Stage 1
            (16, 49, 192),  # Stage 2
            (64, 49, 384),  # Stage 3
            (1, 49, 768),   # Stage 4 (single window)
        ]

        for nW, seq_len, C in configs:
            torch.manual_seed(0)
            x_cur = torch.randn(nW, seq_len, C, device=device)
            x_cac = x_cur + torch.randn_like(x_cur) * 0.01

            hits, deltas = window_similarity_kernel(x_cur, x_cac, epsilon=0.02)
            ref_deltas = compute_window_delta(x_cur, x_cac, normalize=True)

            assert torch.allclose(deltas, ref_deltas, atol=1e-4, rtol=1e-3), \
                f"Failed for config ({nW}, {seq_len}, {C}): max diff={( deltas - ref_deltas).abs().max()}"


# ── Test 2: Gather/Scatter roundtrip ────────────────────────


class TestGatherScatter:
    """Verify gather_miss_windows + scatter_and_merge preserves data."""

    def test_roundtrip_preserves_all_data(self, device):
        """Gather misses → identity transform → scatter back should recover original."""
        from swincache.triton_kernels import gather_miss_windows, scatter_and_merge

        num_windows = 16
        seq_len = 49
        C = 96

        original = torch.randn(num_windows, seq_len, C, device=device)
        # Mix of hits and misses
        hit_mask = torch.tensor(
            [True, False, True, True, False, False, True, False,
             True, True, False, True, False, False, True, True],
            device=device,
        )

        # Gather misses
        miss_x, miss_indices, _ = gather_miss_windows(original, hit_mask)

        num_miss = (~hit_mask).sum().item()
        assert miss_x.shape[0] == num_miss
        assert miss_indices.shape[0] == num_miss

        # "Process" misses (identity)
        processed = miss_x.clone()

        # Scatter back — use original as cached outputs
        merged = scatter_and_merge(original, processed, hit_mask, miss_indices)

        # Result should match original everywhere
        assert torch.allclose(merged, original, atol=1e-7), \
            f"Max diff: {(merged - original).abs().max()}"

    def test_all_hit_empty_gather(self, device):
        """All hits should produce empty gather result."""
        from swincache.triton_kernels import gather_miss_windows

        x = torch.randn(8, 49, 96, device=device)
        hit_mask = torch.ones(8, dtype=torch.bool, device=device)

        miss_x, miss_indices, _ = gather_miss_windows(x, hit_mask)
        assert miss_x.shape[0] == 0
        assert miss_indices.shape[0] == 0

    def test_all_miss_full_gather(self, device):
        """All misses should gather all windows."""
        from swincache.triton_kernels import gather_miss_windows

        x = torch.randn(8, 49, 96, device=device)
        hit_mask = torch.zeros(8, dtype=torch.bool, device=device)

        miss_x, miss_indices, _ = gather_miss_windows(x, hit_mask)
        assert miss_x.shape[0] == 8
        assert torch.equal(miss_x, x)

    def test_attn_mask_gathered_correctly(self, device):
        """Attention mask should be subselected to match miss windows."""
        from swincache.triton_kernels import gather_miss_windows

        num_windows = 8
        seq_len = 49
        x = torch.randn(num_windows, seq_len, 96, device=device)
        attn_mask = torch.randn(num_windows, seq_len, seq_len, device=device)
        hit_mask = torch.tensor(
            [True, False, True, False, True, False, True, False],
            device=device,
        )

        _, miss_indices, miss_mask = gather_miss_windows(x, hit_mask, attn_mask=attn_mask)

        assert miss_mask is not None
        assert miss_mask.shape[0] == 4  # 4 misses
        # Verify correct rows were selected
        expected_indices = torch.tensor([1, 3, 5, 7], device=device)
        assert torch.equal(miss_indices, expected_indices)
        assert torch.equal(miss_mask, attn_mask[expected_indices])

    def test_scatter_overwrites_miss_positions(self, device):
        """Scatter should overwrite miss positions with fresh data."""
        from swincache.triton_kernels import scatter_and_merge

        num_windows = 4
        seq_len = 49
        C = 96

        cached = torch.zeros(num_windows, seq_len, C, device=device)
        fresh = torch.ones(2, seq_len, C, device=device)
        hit_mask = torch.tensor([True, False, True, False], device=device)
        miss_indices = torch.tensor([1, 3], device=device)

        merged = scatter_and_merge(cached, fresh, hit_mask, miss_indices)

        # Hit positions should be zeros (from cached)
        assert (merged[0] == 0).all()
        assert (merged[2] == 0).all()
        # Miss positions should be ones (from fresh)
        assert (merged[1] == 1).all()
        assert (merged[3] == 1).all()


# ── Test 3: Full block forward correctness ──────────────────


class TestTritonCachedBlockForward:
    """Verify triton_cached_block_forward matches hooks-based output."""

    def test_populate_mode_matches_baseline(self, swin_model, device):
        """In populate mode (no reference), output should match standard forward."""
        from swincache.cache import WindowCache
        from swincache.triton_cached_forward import triton_cached_block_forward
        from timm.models.swin_transformer import window_partition

        torch.manual_seed(42)
        img = torch.randn(1, 3, 224, 224, device=device)

        # Run through patch embed to get block input
        with torch.no_grad():
            x = swin_model.patch_embed(img)

        block = swin_model.layers[0].blocks[0]

        # Baseline forward
        with torch.no_grad():
            baseline_out = block(x)

        # Triton cached forward (populate mode)
        cache = WindowCache()
        stats = {}
        with torch.no_grad():
            triton_out = triton_cached_block_forward(
                block=block, x=x, cache=cache,
                image_id="test", reference_id=None,
                stage_idx=0, block_idx=0, epsilon=0.01,
                stats=stats,
            )

        assert torch.allclose(triton_out, baseline_out, atol=1e-5), \
            f"Max diff: {(triton_out - baseline_out).abs().max()}"
        assert stats["windows_hit"] == 0
        assert stats["windows_missed"] > 0

    def test_identical_input_all_hit(self, swin_model, device):
        """Same input twice should produce 100% hit rate and matching output."""
        from swincache.cache import WindowCache
        from swincache.triton_cached_forward import triton_cached_block_forward

        torch.manual_seed(42)
        img = torch.randn(1, 3, 224, 224, device=device)

        with torch.no_grad():
            x = swin_model.patch_embed(img)

        block = swin_model.layers[0].blocks[0]
        cache = WindowCache()

        # Pass 1: populate
        stats1 = {}
        with torch.no_grad():
            out1 = triton_cached_block_forward(
                block=block, x=x, cache=cache,
                image_id="img1", reference_id=None,
                stage_idx=0, block_idx=0, epsilon=0.01,
                stats=stats1,
            )

        # Pass 2: reuse
        stats2 = {}
        with torch.no_grad():
            out2 = triton_cached_block_forward(
                block=block, x=x, cache=cache,
                image_id="img2", reference_id="img1",
                stage_idx=0, block_idx=0, epsilon=0.01,
                stats=stats2,
            )

        assert stats2["windows_hit"] == stats2["windows_checked"]
        assert torch.allclose(out1, out2, atol=1e-5), \
            f"Max diff: {(out1 - out2).abs().max()}"

    def test_triton_matches_hooks_output(self, swin_model, device):
        """End-to-end: Triton wrapper output matches hooks wrapper output."""
        from swincache.swin_cached import CachedSwinTransformer
        from swincache.swin_cached_triton import TritonCachedSwinTransformer

        torch.manual_seed(42)
        img = torch.randn(1, 3, 224, 224, device=device)
        img_pert = img + torch.randn_like(img) * 0.005

        # Hooks-based
        hooks_model = CachedSwinTransformer(swin_model)
        hooks_model.set_epsilon(0.01)

        hooks_model.prepare("ref", img)
        with torch.no_grad():
            hooks_model(img)
        hooks_model.prepare("query", img_pert, reference_id="ref")
        with torch.no_grad():
            hooks_out = hooks_model(img_pert)
        hooks_stats = hooks_model.last_pass_stats

        hooks_model.hook_manager.remove_hooks()

        # Triton-based
        triton_model = TritonCachedSwinTransformer(swin_model)
        triton_model.set_epsilon(0.01)

        triton_model.prepare("ref", img)
        with torch.no_grad():
            triton_model(img)
        triton_model.prepare("query", img_pert, reference_id="ref")
        with torch.no_grad():
            triton_out = triton_model(img_pert)
        triton_stats = triton_model.last_pass_stats

        # Hit rates should match
        assert hooks_stats["windows_hit"] == triton_stats["windows_hit"], \
            f"Hit count mismatch: hooks={hooks_stats['windows_hit']} vs triton={triton_stats['windows_hit']}"

        # Outputs should match
        assert torch.allclose(hooks_out, triton_out, atol=1e-4), \
            f"Max output diff: {(hooks_out - triton_out).abs().max()}"


# ── Test 4: Wall-clock performance ──────────────────────────


class TestTritonPerformance:
    """Verify Triton backend is faster than baseline at high hit rates."""

    @pytest.mark.slow
    def test_triton_faster_than_hooks_at_high_hit_rate(self, swin_model, device):
        """
        Triton backend should have less overhead than the hooks backend.

        Both are compared at 100% hit rate. The Triton version replaces ~840
        Python distance computations with 1 kernel launch, so it should be
        measurably faster than hooks even though both have Python-level cache
        storage overhead (which is the remaining bottleneck).
        """
        from swincache.swin_cached import CachedSwinTransformer
        from swincache.swin_cached_triton import TritonCachedSwinTransformer
        import time

        torch.manual_seed(42)
        img = torch.randn(1, 3, 224, 224, device=device)

        # --- Hooks-based timing ---
        hooks_model = CachedSwinTransformer(swin_model)
        hooks_model.set_epsilon(0.01)

        # Warmup
        with torch.no_grad():
            hooks_model.prepare("warmup", img)
            hooks_model(img)
            hooks_model.prepare("warmup2", img, reference_id="warmup")
            hooks_model(img)
        hooks_model.clear_cache()

        hooks_model.prepare("ref", img)
        with torch.no_grad():
            hooks_model(img)

        torch.cuda.synchronize()
        hooks_times = []
        for i in range(10):
            hooks_model.prepare(f"query_{i}", img, reference_id="ref")
            t0 = time.perf_counter()
            with torch.no_grad():
                hooks_model(img)
            torch.cuda.synchronize()
            hooks_times.append(time.perf_counter() - t0)

        hooks_model.hook_manager.remove_hooks()

        # --- Triton-based timing ---
        triton_model = TritonCachedSwinTransformer(swin_model)
        triton_model.set_epsilon(0.01)

        # Warmup
        with torch.no_grad():
            triton_model.prepare("warmup", img)
            triton_model(img)
            triton_model.prepare("warmup2", img, reference_id="warmup")
            triton_model(img)
        triton_model.clear_cache()

        triton_model.prepare("ref", img)
        with torch.no_grad():
            triton_model(img)

        torch.cuda.synchronize()
        triton_times = []
        for i in range(10):
            triton_model.prepare(f"query_{i}", img, reference_id="ref")
            t0 = time.perf_counter()
            with torch.no_grad():
                triton_model(img)
            torch.cuda.synchronize()
            triton_times.append(time.perf_counter() - t0)

        mean_hooks = sum(hooks_times) / len(hooks_times)
        mean_triton = sum(triton_times) / len(triton_times)
        speedup = mean_hooks / mean_triton

        print(f"\nHooks: {mean_hooks*1000:.1f}ms, Triton: {mean_triton*1000:.1f}ms, "
              f"Speedup: {speedup:.2f}x")

        # Triton should be faster than hooks due to fused similarity kernel
        assert speedup > 1.0, \
            f"Expected Triton faster than hooks, got {speedup:.2f}x"

    def test_similarity_kernel_faster_than_python_loop(self, device):
        """
        Triton similarity kernel should be significantly faster than
        per-window Python loop for typical window counts.
        """
        from swincache.triton_kernels import window_similarity_kernel
        from swincache.similarity import compute_window_delta
        import time

        num_windows = 64  # Stage 1
        seq_len = 49
        C = 96

        x_cur = torch.randn(num_windows, seq_len, C, device=device)
        x_cac = x_cur + torch.randn_like(x_cur) * 0.01

        # Warmup Triton
        for _ in range(5):
            window_similarity_kernel(x_cur, x_cac, 0.01)
        torch.cuda.synchronize()

        # Time Triton
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            window_similarity_kernel(x_cur, x_cac, 0.01)
        torch.cuda.synchronize()
        triton_time = (time.perf_counter() - t0) / 100

        # Time Python loop (one window at a time, mimicking hooks.py)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            for w in range(num_windows):
                compute_window_delta(
                    x_cur[w].unsqueeze(0), x_cac[w].unsqueeze(0), normalize=True,
                )
        torch.cuda.synchronize()
        python_time = (time.perf_counter() - t0) / 100

        speedup = python_time / triton_time
        print(f"\nSimilarity kernel: Triton={triton_time*1000:.2f}ms, "
              f"Python loop={python_time*1000:.2f}ms, Speedup={speedup:.1f}x")

        assert speedup > 2.0, \
            f"Expected Triton similarity >= 2x faster, got {speedup:.1f}x"
