"""Unit tests for similarity computation."""

import torch
import pytest
from swincache.similarity import compute_window_delta, window_similarity, check_sw_msa_hits


class TestWindowDelta:
    def test_identical_windows(self):
        x = torch.randn(49, 96)
        delta = compute_window_delta(x, x)
        assert delta.item() == pytest.approx(0.0, abs=1e-6)

    def test_known_perturbation(self):
        x = torch.zeros(49, 96)
        x_pert = x + 0.01  # uniform perturbation of 0.01 per element
        delta = compute_window_delta(x, x_pert, normalize=True)
        # Expected: ||diff||_F / (sqrt(49) * sqrt(96))
        # ||diff||_F = sqrt(49 * 96) * 0.01
        # normalized = sqrt(49*96) * 0.01 / (sqrt(49) * sqrt(96)) = 0.01
        assert delta.item() == pytest.approx(0.01, rel=1e-3)

    def test_batch_computation(self):
        x1 = torch.randn(4, 49, 96)
        x2 = x1.clone()
        x2[2] += 0.1  # Perturb only window 2
        deltas = compute_window_delta(x1, x2, normalize=True)
        assert deltas.shape == (4,)
        assert deltas[0].item() == pytest.approx(0.0, abs=1e-6)
        assert deltas[1].item() == pytest.approx(0.0, abs=1e-6)
        assert deltas[2].item() > 0.05  # Should be significant
        assert deltas[3].item() == pytest.approx(0.0, abs=1e-6)

    def test_unnormalized(self):
        x = torch.zeros(49, 96)
        x_pert = x + 1.0
        delta_norm = compute_window_delta(x, x_pert, normalize=True)
        delta_raw = compute_window_delta(x, x_pert, normalize=False)
        assert delta_raw > delta_norm


class TestWindowSimilarity:
    def test_identical_all_hit(self):
        x = torch.randn(8, 49, 96)
        hits, deltas = window_similarity(x, x, epsilon=0.01)
        assert hits.all()
        assert (deltas < 1e-6).all()

    def test_large_perturbation_all_miss(self):
        x = torch.randn(8, 49, 96)
        x_pert = x + 1.0
        hits, deltas = window_similarity(x, x_pert, epsilon=0.01)
        assert not hits.any()

    def test_threshold_behavior(self):
        x = torch.zeros(1, 49, 96)
        x_pert = x + 0.005  # delta will be 0.005
        hits_tight, _ = window_similarity(x, x_pert, epsilon=0.003)
        hits_loose, _ = window_similarity(x, x_pert, epsilon=0.01)
        assert not hits_tight[0]
        assert hits_loose[0]

    def test_cosine_metric(self):
        x = torch.randn(4, 49, 96)
        hits, deltas = window_similarity(x, x, epsilon=0.01, metric="cosine")
        assert hits.all()
        assert (deltas < 1e-5).all()


class TestSWMSAHits:
    def test_all_hit_means_all_shifted_hit(self):
        hits = torch.ones(16, dtype=torch.bool)  # 4x4 grid, all hit
        sw_hits = check_sw_msa_hits(hits, 4, 4, shift_size=3, window_size=7)
        assert sw_hits.all()

    def test_one_miss_propagates(self):
        hits = torch.ones(16, dtype=torch.bool)
        hits[5] = False  # One window misses
        sw_hits = check_sw_msa_hits(hits, 4, 4, shift_size=3, window_size=7)
        # At least the miss window and its neighbors should miss in shifted view
        assert not sw_hits.all()
        assert sw_hits.sum() < 16

    def test_all_miss(self):
        hits = torch.zeros(4, dtype=torch.bool)  # 2x2 grid, all miss
        sw_hits = check_sw_msa_hits(hits, 2, 2, shift_size=3, window_size=7)
        assert not sw_hits.any()
