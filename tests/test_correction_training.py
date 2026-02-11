"""
Tests for the correction training pipeline.

Verifies:
1. ActivationCollector captures correct shapes from all blocks
2. Training runs for 1 epoch on 10 synthetic images without crashing
3. Trained correction reduces output error vs. direct reuse on held-out data
"""

import sys
from pathlib import Path

import pytest
import torch

timm = pytest.importorskip("timm")

# Make scripts/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from train_correction import (
    ActivationCollector,
    apply_random_perturbation,
    train_one_step,
    validate_correction,
)


@pytest.fixture(scope="module")
def swin_model():
    """Load Swin-T once for all tests in this module."""
    model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# Expected per-stage: (num_windows, window_area=49, channel_dim)
EXPECTED_SHAPES = {
    (0, 0): (64, 49, 96),
    (0, 1): (64, 49, 96),
    (1, 0): (16, 49, 192),
    (1, 1): (16, 49, 192),
    (2, 0): (4, 49, 384),
    (2, 1): (4, 49, 384),
    (2, 2): (4, 49, 384),
    (2, 3): (4, 49, 384),
    (2, 4): (4, 49, 384),
    (2, 5): (4, 49, 384),
}


class TestActivationCollector:
    def test_captures_all_blocks(self, swin_model):
        """Hooks should fire on all 10 blocks in stages 0-2."""
        collector = ActivationCollector(swin_model)
        collector.register()

        img = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            swin_model(img)

        # 2 + 2 + 6 = 10 blocks
        assert len(collector.captures) == 10
        collector.remove()

    def test_capture_shapes(self, swin_model):
        """Each block's captured input/output should have the right shape."""
        collector = ActivationCollector(swin_model)
        collector.register()

        img = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            swin_model(img)

        for (s, b), expected in EXPECTED_SHAPES.items():
            cap = collector.captures[(s, b)]
            assert cap["input"].shape == expected, (
                f"Block ({s},{b}) input: expected {expected}, got {cap['input'].shape}"
            )
            assert cap["output"].shape == expected, (
                f"Block ({s},{b}) output: expected {expected}, got {cap['output'].shape}"
            )

        collector.remove()

    def test_snapshot_is_independent(self, swin_model):
        """Snapshot should not be affected by subsequent clear()."""
        collector = ActivationCollector(swin_model)
        collector.register()

        img = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            swin_model(img)

        snap = collector.snapshot()
        collector.clear()

        assert len(collector.captures) == 0
        assert len(snap) == 10
        collector.remove()

    def test_captures_on_cpu(self, swin_model):
        """Captured tensors should always be on CPU regardless of model device."""
        collector = ActivationCollector(swin_model)
        collector.register()

        img = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            swin_model(img)

        for cap in collector.captures.values():
            assert cap["input"].device == torch.device("cpu")
            assert cap["output"].device == torch.device("cpu")

        collector.remove()


class TestTrainingLoop:
    def test_train_one_step_runs(self, swin_model):
        """A single training step should produce a scalar loss with grad."""
        from swincache.correction import build_correction_bank_for_swin_t

        device = torch.device("cpu")
        correction_bank = build_correction_bank_for_swin_t()
        correction_bank.train()

        collector = ActivationCollector(swin_model)
        collector.register()

        img = torch.randn(1, 3, 224, 224)
        img_pert = (img + torch.randn_like(img) * 0.02).clamp(0, 1)

        with torch.no_grad():
            collector.clear()
            swin_model(img)
            orig = collector.snapshot()
            collector.clear()
            swin_model(img_pert)
            pert = collector.snapshot()

        loss, per_block = train_one_step(correction_bank, orig, pert, device)

        assert loss.requires_grad
        assert loss.item() > 0
        assert len(per_block) == 10
        # Should be able to backward without error
        loss.backward()

        collector.remove()

    def test_training_10_images_1_epoch(self, swin_model):
        """Training on 10 synthetic images for 1 epoch should not crash."""
        from swincache.correction import build_correction_bank_for_swin_t

        device = torch.device("cpu")
        correction_bank = build_correction_bank_for_swin_t()
        correction_bank.train()
        optimizer = torch.optim.Adam(correction_bank.parameters(), lr=1e-3)

        collector = ActivationCollector(swin_model)
        collector.register()

        losses = []
        for _ in range(10):
            img = torch.randn(1, 3, 224, 224).clamp(0, 1)
            img_pert = apply_random_perturbation(img.squeeze(0), 0.02)
            img_pert = img_pert.unsqueeze(0)

            with torch.no_grad():
                collector.clear()
                swin_model(img)
                orig = collector.snapshot()
                collector.clear()
                swin_model(img_pert)
                pert = collector.snapshot()

            optimizer.zero_grad()
            loss, _ = train_one_step(correction_bank, orig, pert, device)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should not blow up
        assert all(l < 1e6 for l in losses), f"Loss exploded: {losses}"
        collector.remove()


class TestCorrectionEffectiveness:
    def test_trained_correction_reduces_error(self, swin_model):
        """
        After training on synthetic pairs, the correction should reduce
        output approximation error on at least some blocks vs. direct reuse.
        """
        from swincache.correction import build_correction_bank_for_swin_t

        device = torch.device("cpu")
        correction_bank = build_correction_bank_for_swin_t()
        correction_bank.train()
        optimizer = torch.optim.Adam(correction_bank.parameters(), lr=1e-3)

        collector = ActivationCollector(swin_model)
        collector.register()

        # Train on 10 images for 5 epochs (enough for the linear model to fit)
        for _ in range(5):
            for _ in range(10):
                img = torch.randn(1, 3, 224, 224).clamp(0, 1)
                img_pert = (img + torch.randn_like(img) * 0.02).clamp(0, 1)

                with torch.no_grad():
                    collector.clear()
                    swin_model(img)
                    orig = collector.snapshot()
                    collector.clear()
                    swin_model(img_pert)
                    pert = collector.snapshot()

                optimizer.zero_grad()
                loss, _ = train_one_step(correction_bank, orig, pert, device)
                loss.backward()
                optimizer.step()

        # Evaluate on a held-out pair
        correction_bank.eval()
        img = torch.randn(1, 3, 224, 224).clamp(0, 1)
        img_pert = (img + torch.randn_like(img) * 0.02).clamp(0, 1)

        with torch.no_grad():
            collector.clear()
            swin_model(img)
            orig = collector.snapshot()
            collector.clear()
            swin_model(img_pert)
            pert = collector.snapshot()

        improved_count = 0
        total_blocks = 0

        for (s, b) in orig:
            y_orig = orig[(s, b)]["output"]
            y_pert = pert[(s, b)]["output"]
            x_orig = orig[(s, b)]["input"]
            x_pert = pert[(s, b)]["input"]

            output_delta = y_pert - y_orig
            direct_err = output_delta.norm().item()

            input_delta = x_pert - x_orig
            correction = correction_bank.get_correction(s, b)
            with torch.no_grad():
                predicted = input_delta @ correction.A.T + correction.b
            corrected_err = (output_delta - predicted).norm().item()

            if corrected_err < direct_err:
                improved_count += 1
            total_blocks += 1

        # At least some blocks should show improvement
        assert improved_count > 0, (
            f"No blocks improved out of {total_blocks}. "
            f"Training may need more data or epochs."
        )

        collector.remove()

    def test_checkpoint_save_and_load(self, swin_model, tmp_path):
        """Trained correction bank should be saveable and loadable."""
        from swincache.correction import build_correction_bank_for_swin_t

        device = torch.device("cpu")
        correction_bank = build_correction_bank_for_swin_t()
        correction_bank.train()
        optimizer = torch.optim.Adam(correction_bank.parameters(), lr=1e-3)

        collector = ActivationCollector(swin_model)
        collector.register()

        # Train 1 step to modify parameters from initial values
        img = torch.randn(1, 3, 224, 224).clamp(0, 1)
        img_pert = (img + torch.randn_like(img) * 0.02).clamp(0, 1)

        with torch.no_grad():
            collector.clear()
            swin_model(img)
            orig = collector.snapshot()
            collector.clear()
            swin_model(img_pert)
            pert = collector.snapshot()

        optimizer.zero_grad()
        loss, _ = train_one_step(correction_bank, orig, pert, device)
        loss.backward()
        optimizer.step()

        # Save
        ckpt_path = tmp_path / "correction.pt"
        torch.save(correction_bank.state_dict(), ckpt_path)

        # Load into fresh bank and verify weights match
        loaded_bank = build_correction_bank_for_swin_t()
        loaded_bank.load_state_dict(torch.load(ckpt_path, weights_only=True))

        for key in correction_bank.corrections:
            orig_A = correction_bank.corrections[key].A
            loaded_A = loaded_bank.corrections[key].A
            assert torch.equal(orig_A, loaded_A), f"Mismatch in {key}.A"

        collector.remove()
