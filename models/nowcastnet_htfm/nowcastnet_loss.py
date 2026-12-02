"""Decoupled 5-Part Physical Loss for NowcastNet-HTFM + PatchGAN.

Strictly follows Zhang et al. (Nature 2023, NowcastNet) + Ravuri et al. (Nature 2021, DGMR),
calibrated to Beijing 6-minute accumulated rainfall (1 mm/6min = 10 mm/h), with ZERO
classification heads and ZERO evaluation-threshold soft_csi shortcuts:

  Stage-1 Physics (Evolution_Network auxiliary supervision):
    1. L_advect : Intensity-weighted advection-only loss (warp without intensity residual)
    2. L_evo    : Intensity-weighted full evolution loss (warp + intensity residual)
    3. L_motion : Intensity-weighted 1st-order spatial gradient smoothness on optical flow

  Stage-2 Generative + GAN Synergy:
    4. L_gen_phys = 0.60 * L_wreg + 0.40 * L_ms_pool
       - L_wreg    : Intensity-weighted continuous log1p + light physical-mm L1 anchor
                     using linear w(y) = min(1 + 3*y, 24) (no 3x tanh saturation!)
       - L_ms_pool : Multi-scale avg_pool2d (4x4 & 8x8 -> 4km / 8km) intensity-weighted
                     consistency loss, giving local freedom for GAN convective sharpening
                     without max_pool speckle artifacts.
    5. L_adv (in discriminator.py): Temporal-Spatial PatchGAN Hinge adversarial loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def nowcastnet_intensity_weight(
    target_mm: torch.Tensor,
    slope: float = 3.0,
    max_weight: float = 24.0,
) -> torch.Tensor:
    """Linear intensity weighting capped at 24x (calibrated for mm/6min: 8mm -> 24x)."""
    return (1.0 + slope * target_mm.clamp_min(0.0)).clamp_max(max_weight)


def _weighted_log_mm_l1(
    pred_mm: torch.Tensor,
    target_mm: torch.Tensor,
    slope: float = 3.0,
    max_weight: float = 24.0,
    mm_weight: float = 0.15,
    pinball_tau: float = 0.5,
) -> torch.Tensor:
    """Intensity-weighted hybrid log1p + physical-mm loss (symmetric at tau=0.5, asymmetric Pinball when tau>0.5)."""
    p = pred_mm.clamp_min(0.0)
    t = target_mm.clamp_min(0.0)
    w = nowcastnet_intensity_weight(t, slope=slope, max_weight=max_weight)

    diff_log = torch.log1p(t) - torch.log1p(p)
    diff_mm = (t - p).clamp(-25.0, 25.0)
    if abs(pinball_tau - 0.5) < 1e-6:
        log_err = diff_log.abs()
        mm_err = diff_mm.abs()
    else:
        log_err = 2.0 * torch.where(
            diff_log >= 0.0, pinball_tau * diff_log, (1.0 - pinball_tau) * (-diff_log)
        )
        mm_err = 2.0 * torch.where(
            diff_mm >= 0.0, pinball_tau * diff_mm, (1.0 - pinball_tau) * (-diff_mm)
        )
    err = log_err + mm_weight * mm_err
    return (w * err).sum() / w.sum().clamp_min(1.0)


def multiscale_avg_pool_loss(
    pred_mm: torch.Tensor,
    target_mm: torch.Tensor,
    scales: tuple[int, ...] = (4, 8),
    slope: float = 3.0,
    max_weight: float = 24.0,
    mm_weight: float = 0.15,
    pinball_tau: float = 0.5,
) -> torch.Tensor:
    """Multi-scale intensity-weighted avg-pool consistency loss (GAN-friendly)."""
    b, t_out, _, h, w = pred_mm.shape
    p2d = pred_mm.clamp_min(0.0).reshape(b * t_out, 1, h, w)
    t2d = target_mm.clamp_min(0.0).reshape(b * t_out, 1, h, w)

    losses = []
    for k in scales:
        if h < k or w < k:
            continue
        stride = max(1, k // 2)
        p_pool = F.avg_pool2d(p2d, kernel_size=k, stride=stride)
        t_pool = F.avg_pool2d(t2d, kernel_size=k, stride=stride)
        losses.append(
            _weighted_log_mm_l1(
                p_pool,
                t_pool,
                slope=slope,
                max_weight=max_weight,
                mm_weight=mm_weight,
                pinball_tau=pinball_tau,
            )
        )
    if not losses:
        return pred_mm.new_zeros(())
    return sum(losses) / float(len(losses))


def mass_tail_conservation_loss(pred_mm: torch.Tensor, target_mm: torch.Tensor) -> torch.Tensor:
    """Threshold-free physical mass (mean) + spatial spread (std) + p99 extreme tail conservation."""
    p_log = torch.log1p(pred_mm.clamp_min(0.0).squeeze(2))  # (B, T, H, W)
    t_log = torch.log1p(target_mm.clamp_min(0.0).squeeze(2))
    mean_loss = (p_log.mean(dim=(-2, -1)) - t_log.mean(dim=(-2, -1))).abs().mean()
    std_loss = (
        p_log.std(dim=(-2, -1), unbiased=False) - t_log.std(dim=(-2, -1), unbiased=False)
    ).abs().mean()
    p_flat = p_log.reshape(p_log.shape[0], p_log.shape[1], -1)
    t_flat = t_log.reshape(t_log.shape[0], t_log.shape[1], -1)
    q99_loss = (
        torch.quantile(p_flat, 0.99, dim=-1) - torch.quantile(t_flat, 0.99, dim=-1)
    ).abs().mean()
    return mean_loss + 0.5 * std_loss + 0.5 * q99_loss


def log_space_soft_csi_loss(
    pred_mm: torch.Tensor,
    target_mm: torch.Tensor,
    thresholds: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 4.0, 8.0),
    sharpness: float = 6.0,
) -> torch.Tensor:
    """Smooth log1p-space soft CSI over all 6 thresholds including 8.0 mm (alive gradients at high rain)."""
    p_log = torch.log1p(pred_mm.clamp_min(0.0))
    t = target_mm.clamp_min(0.0)
    total = pred_mm.new_zeros(())
    w_sum = 0.0
    for i, thr in enumerate(thresholds):
        thr_log = float(torch.log1p(torch.tensor(thr)).item())
        p_mask = torch.sigmoid((p_log - thr_log) * sharpness)
        t_mask = (t >= thr).to(pred_mm.dtype)
        hits = (p_mask * t_mask).sum()
        misses = ((1.0 - p_mask) * t_mask).sum()
        fas = (p_mask * (1.0 - t_mask)).sum()
        csi = (hits + 1e-5) / (hits + misses + fas + 1e-5)
        w = 1.0 + 0.4 * i
        total = total + w * (1.0 - csi)
        w_sum += w
    return total / max(w_sum, 1.0)


def motion_smoothness_loss(
    motion: torch.Tensor,
    target_mm: torch.Tensor,
    slope: float = 3.0,
    max_weight: float = 24.0,
) -> torch.Tensor:
    """NowcastNet intensity-weighted 1st-order spatial smoothness on 2D optical flow.

    Args:
        motion: ``(B, T_out, 2, H, W)`` optical flow vectors ``(vx, vy)``.
        target_mm: ``(B, T_out, 1, H, W)`` observed rainfall in mm/6min.
    """
    w = nowcastnet_intensity_weight(target_mm, slope=slope, max_weight=max_weight)
    # Spatial finite differences along y (H) and x (W)
    dy = (motion[:, :, :, 1:, :] - motion[:, :, :, :-1, :]).pow(2).sum(dim=2, keepdim=True)
    dx = (motion[:, :, :, :, 1:] - motion[:, :, :, :, :-1]).pow(2).sum(dim=2, keepdim=True)
    wy = w[:, :, :, 1:, :]
    wx = w[:, :, :, :, 1:]
    loss_y = (wy * dy).sum() / wy.sum().clamp_min(1.0)
    loss_x = (wx * dx).sum() / wx.sum().clamp_min(1.0)
    return 0.5 * (loss_y + loss_x)


class NowcastNetPhysicalLoss(nn.Module):
    """Combined physical objective (paired with PatchGAN as the adversarial term).

    Supports three strictly decoupled variants via optional flags:
      * Base 5-part NowcastNet physical loss (pinball_tau=0.5, mass_weight=0.0, csi_weight=0.0)
      * Combo A (threshold-free): pinball_tau=0.65, mass_weight=0.25, csi_weight=0.0
      * Combo B (physical + full-threshold log-space soft CSI incl. 8mm): csi_weight=0.25
    """

    def __init__(
        self,
        slope: float = 3.0,
        max_weight: float = 24.0,
        mm_weight: float = 0.15,
        pixel_weight: float = 0.60,
        pool_weight: float = 0.40,
        pool_scales: tuple[int, ...] = (4, 8),
        evo_weight: float = 0.25,
        motion_weight: float = 1e-3,
        pinball_tau: float = 0.5,
        mass_weight: float = 0.0,
        csi_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.slope = float(slope)
        self.max_weight = float(max_weight)
        self.mm_weight = float(mm_weight)
        self.pixel_weight = float(pixel_weight)
        self.pool_weight = float(pool_weight)
        self.pool_scales = tuple(pool_scales)
        self.evo_weight = float(evo_weight)
        self.motion_weight = float(motion_weight)
        self.pinball_tau = float(pinball_tau)
        self.mass_weight = float(mass_weight)
        self.csi_weight = float(csi_weight)

    def forward(
        self,
        pred_mm: torch.Tensor,
        target_mm: torch.Tensor,
        advect_mm: torch.Tensor | None = None,
        evo_mm: torch.Tensor | None = None,
        motion: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_wreg = _weighted_log_mm_l1(
            pred_mm,
            target_mm,
            slope=self.slope,
            max_weight=self.max_weight,
            mm_weight=self.mm_weight,
            pinball_tau=self.pinball_tau,
        )
        l_pool = multiscale_avg_pool_loss(
            pred_mm,
            target_mm,
            scales=self.pool_scales,
            slope=self.slope,
            max_weight=self.max_weight,
            mm_weight=self.mm_weight,
            pinball_tau=self.pinball_tau,
        )
        total = self.pixel_weight * l_wreg + self.pool_weight * l_pool

        l_mass = pred_mm.new_zeros(())
        if self.mass_weight > 0.0:
            l_mass = mass_tail_conservation_loss(pred_mm, target_mm)
            total = total + self.mass_weight * l_mass

        l_csi = pred_mm.new_zeros(())
        if self.csi_weight > 0.0:
            l_csi = log_space_soft_csi_loss(pred_mm, target_mm)
            total = total + self.csi_weight * l_csi

        l_advect = pred_mm.new_zeros(())
        l_evo = pred_mm.new_zeros(())
        l_motion = pred_mm.new_zeros(())
        if self.evo_weight > 0.0 and evo_mm is not None:
            l_evo = _weighted_log_mm_l1(
                evo_mm,
                target_mm,
                slope=self.slope,
                max_weight=self.max_weight,
                mm_weight=self.mm_weight,
                pinball_tau=self.pinball_tau,
            )
            if advect_mm is not None:
                l_advect = _weighted_log_mm_l1(
                    advect_mm,
                    target_mm,
                    slope=self.slope,
                    max_weight=self.max_weight,
                    mm_weight=self.mm_weight,
                    pinball_tau=self.pinball_tau,
                )
                total = total + self.evo_weight * (0.4 * l_advect + 0.6 * l_evo)
            else:
                total = total + self.evo_weight * l_evo

        if self.motion_weight > 0.0 and motion is not None:
            l_motion = motion_smoothness_loss(
                motion, target_mm, slope=self.slope, max_weight=self.max_weight
            )
            total = total + self.motion_weight * l_motion

        comp = {
            "total": float(total.detach().item()),
            "wreg": float(l_wreg.detach().item()),
            "pool": float(l_pool.detach().item()),
            "mass": float(l_mass.detach().item()),
            "csi": float(l_csi.detach().item()),
            "advect": float(l_advect.detach().item()),
            "evo": float(l_evo.detach().item()),
            "motion": float(l_motion.detach().item()),
        }
        return total, comp
