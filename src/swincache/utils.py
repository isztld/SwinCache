"""Utility functions for SwinCache: FLOPs counting, visualization, image perturbations."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import numpy as np


# ── FLOPs Estimation ─────────────────────────────────────────

def estimate_window_flops(M: int, C: int) -> dict[str, int]:
    """
    Estimate FLOPs for a single Swin Transformer block per window.

    Returns dict with breakdown: attention projections, attention matrix,
    MLP, and total.
    """
    M_sq = M * M

    # Q, K, V, output projections: 4 * M^2 * C * C
    proj_flops = 4 * M_sq * C * C

    # Attention matrix QK^T: M^2 * M^2 * (C/num_heads) * num_heads = M^4 * C
    # Value aggregation AV: same
    attn_flops = 2 * (M ** 4) * C

    # MLP (expansion ratio 4): 2 * M^2 * C * 4C = 8 * M^2 * C^2
    mlp_flops = 8 * M_sq * C * C

    total = proj_flops + attn_flops + mlp_flops

    return {
        "projections": proj_flops,
        "attention_matrix": attn_flops,
        "mlp": mlp_flops,
        "total": total,
    }


def estimate_swin_t_flops(M: int = 7) -> dict:
    """Estimate total FLOPs for Swin-T (224x224) broken down by stage."""
    stages = [
        {"stage": 1, "C": 96, "num_windows": 64, "num_blocks": 2},
        {"stage": 2, "C": 192, "num_windows": 16, "num_blocks": 2},
        {"stage": 3, "C": 384, "num_windows": 4, "num_blocks": 6},
        {"stage": 4, "C": 768, "num_windows": 1, "num_blocks": 2},
    ]

    result = {}
    total = 0
    for s in stages:
        per_window = estimate_window_flops(M, s["C"])
        stage_total = per_window["total"] * s["num_windows"] * s["num_blocks"]
        result[f"stage_{s['stage']}"] = {
            "per_window_per_block": per_window["total"],
            "total": stage_total,
            **s,
        }
        total += stage_total

    result["total"] = total
    return result


def estimate_savings(hit_rates: dict[int, float], M: int = 7) -> dict:
    """
    Estimate compute savings given per-stage cache hit rates.

    Args:
        hit_rates: {stage_number: hit_rate} e.g. {1: 0.8, 2: 0.75, 3: 0.5}

    Returns:
        Dict with saved FLOPs, total FLOPs, savings percentage
    """
    flops = estimate_swin_t_flops(M)
    saved = 0
    cacheable_total = 0
    for stage_num, rate in hit_rates.items():
        key = f"stage_{stage_num}"
        if key in flops:
            stage_flops = flops[key]["total"]
            saved += rate * stage_flops
            cacheable_total += stage_flops

    total = flops["total"]
    return {
        "saved_flops": int(saved),
        "total_flops": total,
        "cacheable_flops": cacheable_total,
        "savings_of_cacheable": saved / cacheable_total if cacheable_total > 0 else 0,
        "savings_of_total": saved / total if total > 0 else 0,
    }


# ── Image Perturbations ─────────────────────────────────────

def add_gaussian_noise(image: torch.Tensor, std: float = 0.02) -> torch.Tensor:
    """Add Gaussian noise to an image tensor (B, C, H, W) or (C, H, W)."""
    noise = torch.randn_like(image) * std
    return (image + noise).clamp(0, 1)


def random_crop_and_resize(
    image: torch.Tensor, scale: float = 0.9
) -> torch.Tensor:
    """
    Take a random crop at `scale` fraction of the image size,
    then resize back to original dimensions.
    """
    if image.dim() == 3:
        image = image.unsqueeze(0)

    B, C, H, W = image.shape
    crop_h, crop_w = int(H * scale), int(W * scale)
    top = torch.randint(0, H - crop_h + 1, (1,)).item()
    left = torch.randint(0, W - crop_w + 1, (1,)).item()

    cropped = image[:, :, top : top + crop_h, left : left + crop_w]
    resized = F.interpolate(cropped, size=(H, W), mode="bilinear", align_corners=False)
    return resized.squeeze(0) if B == 1 else resized


def jpeg_compress(image: torch.Tensor, quality: int = 75) -> torch.Tensor:
    """
    Simulate JPEG compression artifacts.
    Requires PIL. Input/output: (C, H, W) float tensor in [0, 1].
    """
    from PIL import Image
    import io

    if image.dim() == 4:
        return torch.stack([jpeg_compress(img, quality) for img in image])

    # Convert to PIL
    np_img = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    pil_img = Image.fromarray(np_img)

    # Compress and decompress
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    compressed = Image.open(buffer)

    # Convert back
    np_compressed = np.array(compressed).astype(np.float32) / 255.0
    return torch.from_numpy(np_compressed).permute(2, 0, 1).to(image.device)


def apply_color_jitter(
    image: torch.Tensor,
    brightness: float = 0.1,
    contrast: float = 0.1,
    saturation: float = 0.1,
) -> torch.Tensor:
    """Apply random color jitter using torchvision."""
    from torchvision.transforms import ColorJitter

    jitter = ColorJitter(
        brightness=brightness, contrast=contrast, saturation=saturation
    )
    if image.dim() == 3:
        return jitter(image)
    return torch.stack([jitter(img) for img in image])


# ── Spectral Norm Utilities ──────────────────────────────────

def measure_spectral_norms(model: torch.nn.Module) -> dict:
    """
    Measure spectral norms of W_Q, W_K, W_V projection matrices
    across all Swin Transformer blocks.

    Returns dict keyed by (stage, block) with spectral norms per head.
    """
    from scipy.linalg import svdvals

    norms = {}
    for stage_idx, stage in enumerate(model.layers):
        for block_idx, block in enumerate(stage.blocks):
            attn = block.attn
            # timm's WindowAttention stores qkv as a single linear:
            # attn.qkv.weight shape: (3*dim, dim)
            qkv_weight = attn.qkv.weight.detach().cpu().numpy()
            dim = qkv_weight.shape[1]
            out_dim = qkv_weight.shape[0] // 3

            W_Q = qkv_weight[:out_dim, :]
            W_K = qkv_weight[out_dim : 2 * out_dim, :]
            W_V = qkv_weight[2 * out_dim :, :]

            norms[(stage_idx, block_idx)] = {
                "sigma_Q": float(svdvals(W_Q)[0]),
                "sigma_K": float(svdvals(W_K)[0]),
                "sigma_V": float(svdvals(W_V)[0]),
                "dim": dim,
            }

    return norms


# ── Visualization ────────────────────────────────────────────

def visualize_cache_hits(
    image: torch.Tensor,
    hits: torch.Tensor,
    num_windows_h: int,
    num_windows_w: int,
    window_size: int,
    save_path: Optional[str] = None,
) -> None:
    """
    Visualize which windows were cache hits (green overlay) vs misses (red).

    Args:
        image: (C, H, W) input image
        hits: Boolean (num_windows,)
        num_windows_h, num_windows_w: Window grid dimensions
        window_size: M (in patches, not pixels)
        save_path: If provided, save figure to this path
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img_np = image.permute(1, 2, 0).cpu().numpy()
    ax.imshow(img_np)

    H, W = img_np.shape[:2]
    patch_h = H / (num_windows_h * window_size)
    patch_w = W / (num_windows_w * window_size)
    win_h = window_size * patch_h
    win_w = window_size * patch_w

    hit_grid = hits.view(num_windows_h, num_windows_w)
    for r in range(num_windows_h):
        for c in range(num_windows_w):
            color = (0, 1, 0, 0.25) if hit_grid[r, c] else (1, 0, 0, 0.25)
            rect = mpatches.Rectangle(
                (c * win_w, r * win_h), win_w, win_h,
                linewidth=1, edgecolor="white", facecolor=color,
            )
            ax.add_patch(rect)

    ax.set_title(f"Cache Hits: {hits.sum()}/{hits.numel()} ({hits.float().mean():.0%})")
    ax.axis("off")

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    else:
        plt.show()
