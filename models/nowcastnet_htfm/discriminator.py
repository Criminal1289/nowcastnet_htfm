"""Decoupled Temporal-Spatial PatchGAN Discriminator for NowcastNet-HTFM.

Training-only module (never loaded at inference), keeping ``NowcastNetHTFMModel``
and ``scripts/evaluate.py`` 100% unchanged and bit-for-bit compatible.

Design follows Zhang et al. (Nature 2023, NowcastNet) + Ravuri et al. (Nature 2021, DGMR):
  * Conditioned on the shared history sequence ``hist_log`` so the discriminator
    evaluates both spatial convective realism and 6-minute temporal continuity
    across ``T_in + T_out`` frames.
  * 3D temporal convolution stem -> 2D Spectral-Norm residual downsampling blocks
    -> PatchGAN score map (``~1.6M`` parameters, deliberately compact for 23-storm
    small-sample stability).
  * Paired with Hinge GAN loss and lazy R1 gradient penalty in ``scripts/train_htfm_gan.py``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class _DBlock(nn.Module):
    """Spectral-Norm residual downsampling block (no BatchNorm, avoiding train/eval drift)."""

    def __init__(self, in_c: int, out_c: int, downsample: bool = True) -> None:
        super().__init__()
        self.downsample = downsample
        self.conv1 = spectral_norm(nn.Conv2d(in_c, out_c, kernel_size=3, padding=1))
        self.conv2 = spectral_norm(nn.Conv2d(out_c, out_c, kernel_size=3, padding=1))
        self.skip = (
            spectral_norm(nn.Conv2d(in_c, out_c, kernel_size=1, bias=False))
            if (in_c != out_c or downsample)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.leaky_relu(x, 0.2))
        h = self.conv2(F.leaky_relu(h, 0.2))
        if self.downsample:
            h = F.avg_pool2d(h, kernel_size=2, stride=2)
            s = F.avg_pool2d(self.skip(x), kernel_size=2, stride=2)
        else:
            s = self.skip(x)
        return h + s


class TemporalPatchDiscriminator(nn.Module):
    """Lightweight Temporal-Spatial PatchGAN Discriminator for NowcastNet Stage 2.

    Args:
        in_len: number of conditioning history frames (11 in BJ).
        out_len: number of forecast frames (10 in BJ).
        base_c: base channel width (32 -> ~1.6M params, compact for 23 storms).
    """

    def __init__(self, in_len: int = 11, out_len: int = 10, base_c: int = 32) -> None:
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        total_t = in_len + out_len

        # 3D temporal-spatial stem capturing 6-min motion & growth consistency
        self.stem3d = nn.Sequential(
            spectral_norm(nn.Conv3d(1, 8, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1))),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv3d(8, 8, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1))),
            nn.LeakyReLU(0.2, inplace=True),
        )
        t_after = (total_t + 1) // 2  # stride-2 temporal downsample on 21 -> 11

        # 2D spatial PatchGAN pyramid over fused temporal features + direct multi-frame projection
        self.direct_proj = spectral_norm(
            nn.Conv2d(total_t, base_c, kernel_size=3, stride=2, padding=1)
        )
        self.fuse = spectral_norm(nn.Conv2d(8 * t_after + base_c, base_c * 2, kernel_size=1))

        self.block1 = _DBlock(base_c * 2, base_c * 4, downsample=True)   # /4
        self.block2 = _DBlock(base_c * 4, base_c * 6, downsample=True)   # /8
        self.block3 = _DBlock(base_c * 6, base_c * 8, downsample=True)   # /16
        self.block4 = _DBlock(base_c * 8, base_c * 8, downsample=False)
        self.head = spectral_norm(nn.Conv2d(base_c * 8, 1, kernel_size=3, padding=1))

    def forward(self, hist_log: torch.Tensor, future_log: torch.Tensor) -> torch.Tensor:
        """Return PatchGAN realism logits of shape ``(B, 1, H/16, W/16)``.

        Args:
            hist_log: ``(B, T_in, H, W)`` conditioning history in log-rainfall space.
            future_log: ``(B, T_out, H, W)`` real or generated future in log-rainfall space.
        """
        seq = torch.cat([hist_log, future_log], dim=1)  # (B, T_in+T_out, H, W)
        h3d = self.stem3d(seq.unsqueeze(1))             # (B, 8, T', H/2, W/2)
        b, c3, t3, h2, w2 = h3d.shape
        h3d_flat = h3d.reshape(b, c3 * t3, h2, w2)
        h2d = F.leaky_relu(self.direct_proj(seq), 0.2)
        if h2d.shape[-2:] != (h2, w2):
            h2d = F.interpolate(h2d, size=(h2, w2), mode="bilinear", align_corners=False)

        x = self.fuse(torch.cat([h3d_flat, h2d], dim=1))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.head(F.leaky_relu(x, 0.2))


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


def pooled_grid_cell_loss(
    pred_mm: torch.Tensor,
    target_mm: torch.Tensor,
    pool_kernel: int = 4,
) -> torch.Tensor:
    """NowcastNet intensity-weighted pooled grid-cell regularizer (Nature 2023)."""
    p_log = torch.log1p(pred_mm.clamp_min(0.0).squeeze(2))   # (B, T, H, W)
    t_log = torch.log1p(target_mm.clamp_min(0.0).squeeze(2))
    # Match local peak convective cells within each kxk neighborhood
    p_max = F.max_pool2d(p_log, kernel_size=pool_kernel, stride=2)
    t_max = F.max_pool2d(t_log, kernel_size=pool_kernel, stride=2)
    w = 1.0 + 4.0 * t_max.clamp_max(3.5)
    return (w * (p_max - t_max).abs()).sum() / w.sum().clamp_min(1.0)
