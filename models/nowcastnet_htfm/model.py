"""NowcastNet + NWP-HTFM Perturbation adapter for radar_nwp_bench.

Strictly controlled modification of ``models/nowcastnet/model.py``:
the radar projection, Evolution_Network, semi-Lagrangian warp,
Generative_Encoder, Generative_Decoder, spatial padding, and rainfall head are
identical to the ``nowcastnet`` baseline. The sole architectural change is
replacing ``Noise_Projector(z)`` with ``NWPHTFMPerturbationProjector``:

    pert = self.nwp_htfm_projector(x_nwp, batch_size=B, spatial_hw=(H_pad, W_pad))
    feature = torch.cat([evo_feature, pert.z_latent], dim=1)

Key alignment fixes preserved from the design audit:
  * Binds ``nwp_vars`` to ``radar_nwp_bench.data.index.NWP_VARS`` so the 10
    F37/F38 core evolution variables (including ``TTdMean74`` at index 23) are
    indexed without channel misalignment.
  * Aligns ``latent_channels = ngf * 2`` so ``torch.cat([evo_feature, pert.z_latent])``
    matches ``Generative_Decoder``'s ``ic_feature = ngf * 10`` unchanged.
  * Keeps ``--no-nwp`` strict bit-for-bit zero-offset identity via per-sample
    ``_nwp_sample_mask`` and zero-initialized final NWP projection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from radar_nwp_bench.data.index import NWP_VARS as BENCH_NWP_VARS
from radar_nwp_bench.models import register_model
from radar_nwp_bench.models.base import BasePrecipitationModel
from radar_nwp_bench.models.common import floor_at_zero


# F37/F38 锁定的 10 个动力与热力水汽核心演进变量
DEFAULT_EVOL_VARS: tuple[str, ...] = (
    "CAPE", "DVG200", "DVG850", "DVG925", "KI",
    "PWAT", "TTdMean74", "WS500", "WS700", "WS925",
)


# ---------------------------------------------------------------------------
# NWP-HTFM Perturbation Module (from nwp_htfm_perturbation.py)
# ---------------------------------------------------------------------------
@dataclass
class PerturbationOutput:
    """NWP-HTFM 扰动模块统一输出，直接对接 NowcastNet Decoder 与 Flow Matching。"""
    z_latent: torch.Tensor
    z_lead: torch.Tensor
    clock_emb: torch.Tensor
    clock_path: torch.Tensor
    clock_scale: torch.Tensor
    nwp_active_mask: torch.Tensor


def _nwp_sample_mask(
    x_nwp: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """逐样本判断 NWP 是否有效（非全零），支持 --no-nwp 严格零输出。"""
    if x_nwp is None:
        return torch.zeros((batch_size, 1, 1, 1), device=device, dtype=dtype)
    max_abs = x_nwp.detach().abs().amax(dim=(1, 2, 3, 4))
    return (max_abs > 0).to(dtype=dtype).view(batch_size, 1, 1, 1)


def _make_gn(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """选择 <= max_groups 且能整除 num_channels 的最大分组数，兼容奇数/质数输入通道（如 in_len=11）。"""
    g = min(max_groups, num_channels)
    while g > 1 and (num_channels % g) != 0:
        g -= 1
    return nn.GroupNorm(num_groups=g, num_channels=num_channels)


class RandomClockSampler(nn.Module):
    """随机时钟采样器：采样单调非降路径 T_{[0,1]}（T_0 = 0）。"""

    def __init__(
        self,
        clock_type: Literal["alpha_stable", "student_t", "gaussian"] = "alpha_stable",
        n_steps: int = 32,
        alpha: float = 1.7,
        student_df: float = 4.0,
        scale_clip: Optional[float] = 5.0,
    ) -> None:
        super().__init__()
        if clock_type == "alpha_stable" and not (1.0 < alpha < 2.0):
            raise ValueError(f"alpha_stable requires 1.0 < alpha < 2.0, got {alpha}")
        if clock_type == "student_t" and student_df <= 2.0:
            raise ValueError(f"student_t requires df > 2.0 for finite variance, got {student_df}")
        self.clock_type = clock_type
        self.n_steps = n_steps
        self.alpha = float(alpha)
        self.student_df = float(student_df)
        self.scale_clip = scale_clip
        self.register_buffer("time_grid", torch.linspace(0.0, 1.0, n_steps + 1), persistent=False)

    @torch.no_grad()
    def forward(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        n_steps = self.n_steps
        dt = 1.0 / n_steps

        if self.clock_type == "gaussian":
            return self.time_grid.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1).clone()

        if self.clock_type == "student_t":
            conc = torch.full((batch_size, 1), 0.5 * self.student_df, device=device, dtype=torch.float32)
            rate = torch.full((batch_size, 1), 0.5 * self.student_df, device=device, dtype=torch.float32)
            gamma_sample = torch.distributions.Gamma(conc, rate).sample()
            v = 1.0 / gamma_sample.clamp_min(1e-6)
            if self.scale_clip is not None:
                v = v.clamp_max(self.scale_clip ** 2)
            path = v * self.time_grid.to(device=device, dtype=torch.float32).unsqueeze(0)
            return path.to(dtype=dtype)

        gamma = 0.5 * self.alpha
        eps = 1e-6
        u = torch.empty((batch_size, n_steps), device=device, dtype=torch.float32).uniform_(eps, math.pi - eps)
        w = torch.empty((batch_size, n_steps), device=device, dtype=torch.float32).exponential_(1.0).clamp_min(eps)

        term1 = torch.sin(gamma * u) / (torch.sin(u).clamp_min(eps) ** (1.0 / gamma))
        term2 = (torch.sin((1.0 - gamma) * u).clamp_min(eps) / w) ** ((1.0 - gamma) / gamma)
        s_inc = (dt ** (1.0 / gamma)) * term1 * term2

        if self.scale_clip is not None:
            s_inc = s_inc.clamp_max(self.scale_clip ** 2)

        zeros = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
        path = torch.cat([zeros, torch.cumsum(s_inc, dim=1)], dim=1)
        return path.to(dtype=dtype)


class TruncatedLogSignature2D(nn.Module):
    """2D 时间增广路径 Y_i = (t_i, T_i) 的 1~3 阶截断对数签名编码器。"""

    def __init__(self, order: Literal[1, 2, 3] = 2, emb_dim: int = 128) -> None:
        super().__init__()
        if order not in (1, 2, 3):
            raise ValueError(f"order must be 1, 2, or 3, got {order}")
        self.order = order
        self.logsig_dim = {1: 2, 2: 3, 3: 5}[order]
        self.emb_dim = emb_dim

        self.mlp = nn.Sequential(
            nn.Linear(self.logsig_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )

    @staticmethod
    def _compute_logsig(t_grid: torch.Tensor, clock_path: torch.Tensor, order: int) -> torch.Tensor:
        b, seq_len = clock_path.shape
        device, dtype = clock_path.device, clock_path.dtype
        dt = (t_grid[1:] - t_grid[:-1]).to(device=device, dtype=dtype).view(1, seq_len - 1).expand(b, -1)
        d_t = clock_path[:, 1:] - clock_path[:, :-1]
        d_y = torch.stack([dt, d_t], dim=-1)

        if order == 1:
            return d_y.sum(dim=1)

        d_y32 = d_y.float()
        s1 = torch.zeros((b, 2), device=device, dtype=torch.float32)
        s2 = torch.zeros((b, 2, 2), device=device, dtype=torch.float32)
        s3 = torch.zeros((b, 2, 2, 2), device=device, dtype=torch.float32) if order == 3 else None

        for i in range(seq_len - 1):
            dy = d_y32[:, i, :]
            dy2 = dy.unsqueeze(2) * dy.unsqueeze(1)
            if order == 3:
                dy3 = dy2.unsqueeze(3) * dy.unsqueeze(1).unsqueeze(2)
                s3 = (
                    s3
                    + s2.unsqueeze(3) * dy.unsqueeze(1).unsqueeze(2)
                    + 0.5 * s1.unsqueeze(2).unsqueeze(3) * dy2.unsqueeze(1)
                    + (1.0 / 6.0) * dy3
                )
            s2 = s2 + s1.unsqueeze(2) * dy.unsqueeze(1) + 0.5 * dy2
            s1 = s1 + dy

        levy_area = 0.5 * (s2[:, 0, 1] - s2[:, 1, 0]).unsqueeze(-1)
        if order == 2:
            return torch.cat([s1, levy_area], dim=-1).to(dtype=dtype)

        s1_s2 = s1.unsqueeze(2).unsqueeze(3) * s2.unsqueeze(1)
        s2_s1 = s2.unsqueeze(3) * s1.unsqueeze(1).unsqueeze(2)
        s1_3 = s1.unsqueeze(2).unsqueeze(3) * s1.unsqueeze(1).unsqueeze(3) * s1.unsqueeze(1).unsqueeze(2)
        log3 = s3 - 0.5 * (s1_s2 + s2_s1) + (1.0 / 3.0) * s1_3

        h3_1 = log3[:, 0, 0, 1].unsqueeze(-1)
        h3_2 = (-log3[:, 0, 1, 1]).unsqueeze(-1)
        return torch.cat([s1, levy_area, h3_1, h3_2], dim=-1).to(dtype=dtype)

    def forward(self, t_grid: torch.Tensor, clock_path: torch.Tensor) -> torch.Tensor:
        raw_logsig = self._compute_logsig(t_grid, clock_path, self.order)
        compressed = torch.asinh(raw_logsig)
        return self.mlp(compressed)


class DualLeadNWPPerturbationEncoder(nn.Module):
    """双时效 NWP 局地对流物理扰动编码器（10 核心动力热力变量 + 空间零均值异常 + 样本级 NWP Dropout + tanh 有界 + 末层零初始化）。"""

    def __init__(
        self,
        out_channels: int,
        hidden_channels: int = 48,
        downsample_factor: int = 8,
        in_nwp_c: int = 27,
        nwp_vars: Sequence[str] = BENCH_NWP_VARS,
        evol_vars: Sequence[str] = DEFAULT_EVOL_VARS,
        keep_spatial_mean: bool = False,
        nwp_drop_prob: float = 0.25,
    ) -> None:
        super().__init__()
        self.keep_spatial_mean = bool(keep_spatial_mean)
        self.nwp_drop_prob = float(nwp_drop_prob)
        avail = tuple(nwp_vars)[:in_nwp_c]
        if evol_vars is not None and all(v in avail for v in evol_vars):
            self.evol_indices: tuple[int, ...] = tuple(avail.index(v) for v in evol_vars)
        else:
            self.evol_indices = tuple(range(in_nwp_c))
        in_channels = len(self.evol_indices) * 2
        self.downsample_factor = downsample_factor
        self.out_channels = out_channels

        n_down = int(round(math.log2(downsample_factor)))
        if 2 ** n_down != downsample_factor:
            raise ValueError(f"downsample_factor must be power of 2, got {downsample_factor}")

        layers: list[nn.Module] = []
        c_in = in_channels
        for i in range(n_down):
            c_out = hidden_channels if i < n_down - 1 else out_channels
            layers.extend([
                nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1),
                _make_gn(c_out),
                nn.SiLU(),
            ])
            c_in = c_out

        self.encoder = nn.Sequential(*layers)
        self.proj = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x_nwp: Optional[torch.Tensor],
        batch_size: int,
        latent_hw: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        active_mask = _nwp_sample_mask(x_nwp, batch_size, device, dtype)
        if x_nwp is None:
            zero_feat = torch.zeros(
                (batch_size, self.out_channels, latent_hw[0], latent_hw[1]),
                device=device,
                dtype=dtype,
            )
            return zero_feat, active_mask

        # 训练期样本级 NWP 模态 Dropout（迫使主干以雷达物理演化为主，抑制背景过拟合）
        if self.training and self.nwp_drop_prob > 0.0:
            keep = (
                torch.rand((batch_size, 1, 1, 1), device=device) >= self.nwp_drop_prob
            ).to(dtype=dtype)
            active_mask = active_mask * keep

        if len(self.evol_indices) == x_nwp.shape[2]:
            nwp0 = x_nwp[:, 0]
            nwp1 = x_nwp[:, -1]
        else:
            idx = torch.tensor(self.evol_indices, device=x_nwp.device, dtype=torch.long)
            nwp0 = x_nwp[:, 0].index_select(dim=1, index=idx)
            nwp1 = x_nwp[:, -1].index_select(dim=1, index=idx)
        dnwp = nwp1 - nwp0
        nwp_phys = torch.cat([nwp0, dnwp], dim=1)

        feat = self.proj(self.encoder(nwp_phys))
        if feat.shape[-2:] != latent_hw:
            feat = F.interpolate(feat, size=latent_hw, mode="bilinear", align_corners=False)

        if not self.keep_spatial_mean:
            feat = feat - feat.mean(dim=(-2, -1), keepdim=True)
        feat = torch.tanh(feat) * active_mask
        return feat, active_mask


class _FiLMResBlock(nn.Module):
    """支持时钟对数签名 FiLM 调制的轻量残差块。"""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = _make_gn(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = _make_gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class NWPHTFMPerturbationProjector(nn.Module):
    """NowcastNet NoiseProjector 的物理条件重尾替代模块。"""

    def __init__(
        self,
        latent_channels: int = 64,
        noise_channels: int = 32,
        lead_channels: int = 32,
        out_len: int = 10,
        clock_type: Literal["alpha_stable", "student_t", "gaussian"] = "alpha_stable",
        clock_steps: int = 32,
        clock_alpha: float = 1.7,
        scale_clip: Optional[float] = 5.0,
        logsig_order: Literal[1, 2, 3] = 2,
        clock_emb_dim: int = 128,
        in_nwp_c: int = 27,
        nwp_vars: Sequence[str] = BENCH_NWP_VARS,
        evol_vars: Sequence[str] = DEFAULT_EVOL_VARS,
        lead_0_zero: bool = True,
        keep_spatial_mean: bool = False,
        nwp_drop_prob: float = 0.25,
        eps_zero_prob: float = 0.25,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.noise_channels = noise_channels
        self.lead_channels = lead_channels
        self.out_len = out_len
        self.lead_0_zero = lead_0_zero
        self.eps_zero_prob = float(eps_zero_prob)

        self.clock_sampler = RandomClockSampler(
            clock_type=clock_type,
            n_steps=clock_steps,
            alpha=clock_alpha,
            scale_clip=scale_clip,
        )
        self.logsig_encoder = TruncatedLogSignature2D(
            order=logsig_order,
            emb_dim=clock_emb_dim,
        )
        self.nwp_encoder = DualLeadNWPPerturbationEncoder(
            out_channels=noise_channels,
            hidden_channels=48,
            downsample_factor=8,
            in_nwp_c=in_nwp_c,
            nwp_vars=nwp_vars,
            evol_vars=evol_vars,
            keep_spatial_mean=keep_spatial_mean,
            nwp_drop_prob=nwp_drop_prob,
        )

        self.in_conv = nn.Conv2d(noise_channels, 64, kernel_size=3, padding=1)
        self.block1 = _FiLMResBlock(64, 128, clock_emb_dim)
        self.block2 = _FiLMResBlock(128, latent_channels, clock_emb_dim)

        self.lead_proj = nn.Conv2d(noise_channels, lead_channels, kernel_size=1)
        self.nwp_scale = nn.Parameter(torch.tensor(0.5))

        if lead_0_zero:
            tau = torch.linspace(0.0, 1.0, out_len)
        else:
            tau = torch.arange(1, out_len + 1, dtype=torch.float32) / float(out_len)
        self.register_buffer("lead_weights", tau.view(1, out_len, 1, 1, 1), persistent=False)

    def forward(
        self,
        x_nwp: Optional[torch.Tensor],
        batch_size: int,
        spatial_hw: tuple[int, int] = (64, 64),
        eps_noise: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> PerturbationOutput:
        device = x_nwp.device if x_nwp is not None else self.in_conv.weight.device
        dtype = x_nwp.dtype if x_nwp is not None else self.in_conv.weight.dtype
        latent_hw = (spatial_hw[0] // 8, spatial_hw[1] // 8)
        unit_clock = (
            self.clock_sampler.time_grid.to(device=device, dtype=dtype)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )

        if deterministic:
            clock_path = unit_clock
            if eps_noise is None:
                eps_noise = torch.zeros(
                    (batch_size, self.noise_channels, *latent_hw), device=device, dtype=dtype
                )
        else:
            clock_path = self.clock_sampler(batch_size, device, dtype)
            if eps_noise is None:
                eps_noise = torch.randn(
                    (batch_size, self.noise_channels, *latent_hw), device=device, dtype=dtype
                )
            # 训练期以 eps_zero_prob 对齐确定性路径，避免验证期分布跳变
            if self.training and self.eps_zero_prob > 0.0:
                stoch_mask = (
                    torch.rand((batch_size, 1), device=device) >= self.eps_zero_prob
                ).to(dtype=dtype)
                clock_path = stoch_mask * clock_path + (1.0 - stoch_mask) * unit_clock
                eps_noise = eps_noise * stoch_mask.view(batch_size, 1, 1, 1)

        clock_emb = self.logsig_encoder(self.clock_sampler.time_grid, clock_path)
        clock_scale = torch.sqrt(clock_path[:, -1].clamp_min(1e-6)).view(batch_size, 1, 1, 1)
        z_stochastic = clock_scale * eps_noise

        z_phys, active_mask = self.nwp_encoder(x_nwp, batch_size, latent_hw, device, dtype)

        z_fused = z_stochastic + self.nwp_scale * z_phys
        h = self.in_conv(z_fused)
        h = self.block1(h, clock_emb)
        z_latent = self.block2(h, clock_emb)

        tau = self.lead_weights.to(device=device, dtype=dtype)
        lead_idx = torch.linspace(1, clock_path.shape[1] - 1, self.out_len, device=device).long()
        lead_clock_scale = torch.sqrt(clock_path[:, lead_idx].clamp_min(1e-6)).view(
            batch_size, self.out_len, 1, 1, 1
        )

        z_phys_lead = self.lead_proj(z_phys).unsqueeze(1) * tau * self.nwp_scale
        z_stoch_lead = self.lead_proj(eps_noise).unsqueeze(1) * lead_clock_scale
        z_lead = z_stoch_lead + z_phys_lead

        return PerturbationOutput(
            z_latent=z_latent,
            z_lead=z_lead,
            clock_emb=clock_emb,
            clock_path=clock_path,
            clock_scale=clock_scale,
            nwp_active_mask=active_mask,
        )


# ---------------------------------------------------------------------------
# Official NowcastNet Backbone (identical to models/nowcastnet/model.py)
# ---------------------------------------------------------------------------
def make_grid(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.size()
    xx = torch.arange(0, w, device=x.device, dtype=x.dtype).view(1, -1).repeat(h, 1)
    yy = torch.arange(0, h, device=x.device, dtype=x.dtype).view(-1, 1).repeat(1, w)
    xx = xx.view(1, 1, h, w).repeat(b, 1, 1, 1)
    yy = yy.view(1, 1, h, w).repeat(b, 1, 1, 1)
    return torch.cat((xx, yy), dim=1)


def warp(
    x: torch.Tensor,
    flow: torch.Tensor,
    grid: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
) -> torch.Tensor:
    _, _, h, w = x.size()
    vgrid = grid + flow
    vx = 2.0 * vgrid[:, 0, :, :] / max(w - 1, 1) - 1.0
    vy = 2.0 * vgrid[:, 1, :, :] / max(h - 1, 1) - 1.0
    vgrid_norm = torch.stack((vx, vy), dim=-1)
    return F.grid_sample(
        x, vgrid_norm, padding_mode=padding_mode, mode=mode, align_corners=True
    )


class DoubleConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int = 3,
        mid_channels: Optional[int] = None,
        use_group_norm: bool = True,
    ) -> None:
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        norm_fn = _make_gn if use_group_norm else nn.BatchNorm2d
        self.double_conv = nn.Sequential(
            norm_fn(in_channels),
            nn.ReLU(inplace=True),
            spectral_norm(
                nn.Conv2d(in_channels, mid_channels, kernel_size=kernel, padding=kernel // 2)
            ),
            norm_fn(mid_channels),
            nn.ReLU(inplace=True),
            spectral_norm(
                nn.Conv2d(mid_channels, out_channels, kernel_size=kernel, padding=kernel // 2)
            ),
        )
        self.single_conv = nn.Sequential(
            norm_fn(in_channels),
            spectral_norm(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2)
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x) + self.single_conv(x)


class Down(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int = 3,
        use_group_norm: bool = True,
    ) -> None:
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, kernel, use_group_norm=use_group_norm),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
        kernel: int = 3,
        use_group_norm: bool = True,
    ) -> None:
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(
                in_channels,
                out_channels,
                kernel=kernel,
                mid_channels=in_channels // 2,
                use_group_norm=use_group_norm,
            )
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(
                in_channels, out_channels, kernel, use_group_norm=use_group_norm
            )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(
            x1,
            [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
        )
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Evolution_Network(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        base_c: int = 64,
        bilinear: bool = True,
        use_group_norm: bool = True,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.inc = DoubleConv(n_channels, base_c, use_group_norm=use_group_norm)
        self.down1 = Down(base_c * 1, base_c * 2, use_group_norm=use_group_norm)
        self.down2 = Down(base_c * 2, base_c * 4, use_group_norm=use_group_norm)
        self.down3 = Down(base_c * 4, base_c * 8, use_group_norm=use_group_norm)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor, use_group_norm=use_group_norm)

        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear, use_group_norm=use_group_norm)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear, use_group_norm=use_group_norm)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear, use_group_norm=use_group_norm)
        self.up4 = Up(base_c * 2, base_c * 1, bilinear, use_group_norm=use_group_norm)
        self.outc = OutConv(base_c * 1, n_classes)
        self.gamma = nn.Parameter(torch.zeros(1, n_classes, 1, 1), requires_grad=True)

        self.up1_v = Up(base_c * 16, base_c * 8 // factor, bilinear, use_group_norm=use_group_norm)
        self.up2_v = Up(base_c * 8, base_c * 4 // factor, bilinear, use_group_norm=use_group_norm)
        self.up3_v = Up(base_c * 4, base_c * 2 // factor, bilinear, use_group_norm=use_group_norm)
        self.up4_v = Up(base_c * 2, base_c * 1, bilinear, use_group_norm=use_group_norm)
        self.outc_v = OutConv(base_c * 1, n_classes * 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        out = self.up1(x5, x4)
        out = self.up2(out, x3)
        out = self.up3(out, x2)
        out = self.up4(out, x1)
        out = self.outc(out) * self.gamma

        v = self.up1_v(x5, x4)
        v = self.up2_v(v, x3)
        v = self.up3_v(v, x2)
        v = self.up4_v(v, x1)
        v = self.outc_v(v)
        return out, v


class SPADE(nn.Module):
    def __init__(self, norm_nc: int, label_nc: int) -> None:
        super().__init__()
        self.param_free_norm = nn.InstanceNorm2d(norm_nc, affine=False)
        nhidden = 64
        ks = 3
        pw = ks // 2
        self.mlp_shared = nn.Sequential(
            nn.ReflectionPad2d(pw),
            nn.Conv2d(label_nc, nhidden, kernel_size=ks, padding=0),
            nn.ReLU(),
        )
        self.pad = nn.ReflectionPad2d(pw)
        self.mlp_gamma = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=0)
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=0)

    def forward(self, x: torch.Tensor, evo: torch.Tensor) -> torch.Tensor:
        normalized = self.param_free_norm(x)
        evo_resized = F.adaptive_avg_pool2d(evo, output_size=x.size()[2:])
        actv = self.mlp_shared(evo_resized)
        gamma = self.mlp_gamma(self.pad(actv))
        beta = self.mlp_beta(self.pad(actv))
        return normalized * (1.0 + gamma) + beta


class GenBlock(nn.Module):
    def __init__(
        self,
        fin: int,
        fout: int,
        opt: SimpleNamespace,
        use_se: bool = False,
        dilation: int = 1,
        double_conv: bool = False,
    ) -> None:
        super().__init__()
        self.learned_shortcut = fin != fout
        fmiddle = min(fin, fout)
        self.opt = opt
        self.double_conv = double_conv

        self.pad = nn.ReflectionPad2d(dilation)
        self.conv_0 = spectral_norm(
            nn.Conv2d(fin, fmiddle, kernel_size=3, padding=0, dilation=dilation)
        )
        self.conv_1 = spectral_norm(
            nn.Conv2d(fmiddle, fout, kernel_size=3, padding=0, dilation=dilation)
        )
        if self.learned_shortcut:
            self.conv_s = spectral_norm(nn.Conv2d(fin, fout, kernel_size=1, bias=False))

        ic = opt.evo_ic
        self.norm_0 = SPADE(fin, ic)
        self.norm_1 = SPADE(fmiddle, ic)
        if self.learned_shortcut:
            self.norm_s = SPADE(fin, ic)

    def forward(self, x: torch.Tensor, evo: torch.Tensor) -> torch.Tensor:
        x_s = self.shortcut(x, evo)
        dx = self.conv_0(self.pad(self.actvn(self.norm_0(x, evo))))
        if self.double_conv:
            dx = self.conv_1(self.pad(self.actvn(self.norm_1(dx, evo))))
        return x_s + dx

    def shortcut(self, x: torch.Tensor, evo: torch.Tensor) -> torch.Tensor:
        if self.learned_shortcut:
            return self.conv_s(self.norm_s(x, evo))
        return x

    @staticmethod
    def actvn(x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x, 2e-1)


class Generative_Encoder(nn.Module):
    def __init__(
        self,
        n_channels: int,
        base_c: int = 64,
        use_group_norm: bool = True,
        dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        self.inc = DoubleConv(n_channels, base_c, kernel=3, use_group_norm=use_group_norm)
        self.down1 = Down(base_c * 1, base_c * 2, 3, use_group_norm=use_group_norm)
        self.down2 = Down(base_c * 2, base_c * 4, 3, use_group_norm=use_group_norm)
        self.down3 = Down(base_c * 4, base_c * 8, 3, use_group_norm=use_group_norm)
        self.drop = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inc(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.drop(self.down3(x))
        return x


class Generative_Decoder(nn.Module):
    def __init__(self, opt: SimpleNamespace) -> None:
        super().__init__()
        self.opt = opt
        nf = opt.ngf
        ic = opt.ic_feature

        self.fc = nn.Conv2d(ic, 8 * nf, 3, padding=1)
        self.head_0 = GenBlock(8 * nf, 8 * nf, opt)
        self.G_middle_0 = GenBlock(8 * nf, 4 * nf, opt, double_conv=True)
        self.G_middle_1 = GenBlock(4 * nf, 4 * nf, opt, double_conv=True)
        self.up_0 = GenBlock(4 * nf, 2 * nf, opt)
        self.up_1 = GenBlock(2 * nf, 1 * nf, opt, double_conv=True)
        self.up_2 = GenBlock(1 * nf, 1 * nf, opt, double_conv=True)

        self.conv_img = nn.Conv2d(nf, self.opt.gen_oc, 3, padding=1)
        self.up = nn.Upsample(scale_factor=2)
        dropout_p = float(getattr(opt, "dropout_p", 0.15))
        self.drop = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity()

    def forward_features(self, x: torch.Tensor, evo: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = self.drop(self.head_0(x, evo))
        x = self.up(x)
        x = self.G_middle_0(x, evo)
        x = self.drop(self.G_middle_1(x, evo))
        x = self.up(x)
        x = self.up_0(x, evo)
        x = self.up(x)
        x = self.up_1(x, evo)
        x = self.up_2(x, evo)
        return F.leaky_relu(x, 2e-1)

    def forward(self, x: torch.Tensor, evo: torch.Tensor) -> torch.Tensor:
        return self.conv_img(self.forward_features(x, evo))


CASCADE_THRESHOLDS: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 4.0, 8.0)


class CascadeTierHead(nn.Module):
    """Lightweight FiLM-modulated conditional tier head (~0.11M params).

    Reads frozen backbone features + frozen EvoNet forecast + full-resolution
    10-channel 3D radar summary + full-resolution 10-variable NWP anomalies
    (zero-bias so --no-nwp is strictly bit-exact zero) + previous-tier probability
    gating, modulated by the NWP-HTFM heavy-tailed clock log-signature.
    """

    def __init__(
        self,
        dec_c: int,
        evo_c: int,
        radar_3d_c: int,
        nwp_phys_c: int,
        out_len: int,
        clock_emb_dim: int,
        has_prev: bool,
        hidden_c: int = 48,
    ) -> None:
        super().__init__()
        self.has_prev = has_prev
        in_c = dec_c + evo_c + radar_3d_c + (2 * out_len if has_prev else 0)
        self.base_proj = nn.Conv2d(in_c, hidden_c, kernel_size=1)
        # bias=False guarantees exact zero contribution under --no-nwp
        self.nwp_proj = nn.Conv2d(nwp_phys_c, hidden_c, kernel_size=1, bias=False)
        nn.init.zeros_(self.nwp_proj.weight)
        self.in_norm = nn.GroupNorm(num_groups=min(8, hidden_c), num_channels=hidden_c)
        self.block1 = _FiLMResBlock(hidden_c, hidden_c, clock_emb_dim)
        self.block2 = _FiLMResBlock(hidden_c, hidden_c, clock_emb_dim)
        self.out_conv = nn.Conv2d(hidden_c, out_len, kernel_size=1)

    def forward(
        self,
        dec_feat: torch.Tensor,
        evo_result: torch.Tensor,
        radar_3d_raw: torch.Tensor,
        nwp_phys_full: torch.Tensor,
        clock_emb: torch.Tensor,
        prev_prob: Optional[torch.Tensor] = None,
        prev_cond_prob: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts = [dec_feat, evo_result, radar_3d_raw]
        if self.has_prev:
            assert prev_prob is not None and prev_cond_prob is not None
            parts.extend([prev_prob, prev_cond_prob])
        h = self.base_proj(torch.cat(parts, dim=1)) + self.nwp_proj(nwp_phys_full)
        h = F.silu(self.in_norm(h))
        h = self.block1(h, clock_emb)
        h = self.block2(h, clock_emb)
        return self.out_conv(h)


# ---------------------------------------------------------------------------
# Registered Benchmark Model: nowcastnet_htfm
# ---------------------------------------------------------------------------
@register_model("nowcastnet_htfm")
class NowcastNetHTFMModel(BasePrecipitationModel):
    """Official NowcastNet with Noise_Projector replaced by NWPHTFMPerturbationProjector."""

    def __init__(
        self,
        in_radar_c: int = 10,
        in_nwp_c: int = 27,
        in_len: int = 11,
        out_len: int = 10,
        out_channels: int = 1,
        ngf: int = 32,
        evo_base_c: int = 32,
        evo_scale: float = 1.0,
        warp_mode: str = "bilinear",
        noise_channels: int = 32,
        lead_channels: int = 32,
        clock_type: Literal["alpha_stable", "student_t", "gaussian"] = "alpha_stable",
        clock_steps: int = 32,
        clock_alpha: float = 1.7,
        scale_clip: Optional[float] = 5.0,
        logsig_order: Literal[1, 2, 3] = 2,
        clock_emb_dim: int = 128,
        lead_0_zero: bool = True,
        nwp_drop_prob: float = 0.25,
        eps_zero_prob: float = 0.25,
        dropout_p: float = 0.15,
        use_group_norm: bool = True,
        evo_use_group_norm: bool = True,
        detach_warp: bool = True,
        eval_deterministic: bool = False,
        eval_ensemble_k: int = 4,
        eval_seed: int = 1234,
        evo_ckpt: Optional[str] = None,
        freeze_evo: bool = False,
        use_cascade_head: bool = False,
        cascade_hidden: int = 48,
        use_z_lead: bool = False,
        keep_spatial_mean: bool = False,
    ) -> None:
        super().__init__(
            in_radar_c=in_radar_c,
            in_nwp_c=in_nwp_c,
            in_len=in_len,
            out_len=out_len,
            out_channels=out_channels,
        )
        self.ngf = ngf
        self.evo_base_c = evo_base_c
        self.evo_scale = evo_scale
        self.warp_mode = warp_mode
        self.scale_clip = scale_clip
        self.nwp_drop_prob = float(nwp_drop_prob)
        self.eps_zero_prob = float(eps_zero_prob)
        self.dropout_p = float(dropout_p)
        self.use_group_norm = bool(use_group_norm)
        self.evo_use_group_norm = bool(evo_use_group_norm)
        self.detach_warp = bool(detach_warp)
        self.eval_deterministic = bool(eval_deterministic)
        self.eval_ensemble_k = int(eval_ensemble_k)
        self.eval_seed = int(eval_seed)
        self.evo_ckpt = evo_ckpt
        self.freeze_evo = bool(freeze_evo)
        self.use_cascade_head = bool(use_cascade_head)
        self.use_z_lead = bool(use_z_lead)
        self.keep_spatial_mean = bool(keep_spatial_mean)
        self.cascade_thresholds = CASCADE_THRESHOLDS
        self.frozen_backbone = False
        self.frozen_tiers: set[int] = set()

        if in_radar_c > 1:
            self.radar_proj = nn.Conv2d(in_radar_c, 1, kernel_size=1)
            nn.init.constant_(self.radar_proj.weight, 1.0 / in_radar_c)
            nn.init.zeros_(self.radar_proj.bias)
        else:
            self.radar_proj = nn.Identity()

        radar_3d_enc_c = 16 if self.use_cascade_head else 0
        total_length = in_len + out_len + radar_3d_enc_c
        latent_channels = ngf * 2  # matches original Noise_Projector output channels
        opt = SimpleNamespace(
            ngf=ngf,
            ic_feature=ngf * 8 + latent_channels,  # 10 * ngf, identical to NowcastNet
            evo_ic=out_len,
            gen_oc=out_len,
            dropout_p=self.dropout_p,
        )
        self.evo_net = Evolution_Network(
            in_len, out_len, base_c=evo_base_c, use_group_norm=self.evo_use_group_norm
        )
        self.gen_enc = Generative_Encoder(
            total_length,
            base_c=ngf,
            use_group_norm=self.use_group_norm,
            dropout_p=self.dropout_p,
        )
        self.gen_dec = Generative_Decoder(opt)

        # Sole architectural replacement: NWP-HTFM heavy-tailed perturbation projector
        self.nwp_htfm_projector = NWPHTFMPerturbationProjector(
            latent_channels=latent_channels,
            noise_channels=noise_channels,
            lead_channels=lead_channels,
            out_len=out_len,
            clock_type=clock_type,
            clock_steps=clock_steps,
            clock_alpha=clock_alpha,
            scale_clip=scale_clip,
            logsig_order=logsig_order,
            clock_emb_dim=clock_emb_dim,
            in_nwp_c=in_nwp_c,
            nwp_vars=BENCH_NWP_VARS,
            evol_vars=DEFAULT_EVOL_VARS,
            lead_0_zero=lead_0_zero,
            keep_spatial_mean=self.keep_spatial_mean,
            nwp_drop_prob=self.nwp_drop_prob,
            eps_zero_prob=self.eps_zero_prob,
        )

        if self.use_z_lead:
            # Zero-init per-lead projection (bias=False preserves bit-exact zero under --no-nwp)
            self.z_lead_to_evo = nn.Conv2d(lead_channels, 1, kernel_size=1, bias=False)
            nn.init.zeros_(self.z_lead_to_evo.weight)
        else:
            self.z_lead_to_evo = None

        if self.use_cascade_head:
            radar_3d_c = 3 * in_radar_c
            nwp_phys_c = 2 * len(self.nwp_htfm_projector.nwp_encoder.evol_indices)
            self.radar_3d_enc = nn.Sequential(
                nn.Conv2d(radar_3d_c, radar_3d_enc_c, kernel_size=1),
                nn.GroupNorm(num_groups=4, num_channels=radar_3d_enc_c),
                nn.SiLU(),
            )
            self.cascade_heads = nn.ModuleList(
                [
                    CascadeTierHead(
                        dec_c=ngf,
                        evo_c=out_len,
                        radar_3d_c=radar_3d_c,
                        nwp_phys_c=nwp_phys_c,
                        out_len=out_len,
                        clock_emb_dim=clock_emb_dim,
                        has_prev=(k > 0),
                        hidden_c=cascade_hidden,
                    )
                    for k in range(len(CASCADE_THRESHOLDS))
                ]
            )
            self.register_buffer(
                "cascade_cal_thresholds",
                torch.full((len(CASCADE_THRESHOLDS),), 0.5, dtype=torch.float32),
            )

        if evo_ckpt:
            self.load_evo_weights(evo_ckpt)
        if self.freeze_evo:
            self.set_evo_frozen(True)

    def load_evo_weights(self, ckpt_path: str) -> None:
        """Load pretrained radar_proj + evo_net weights (decoupled Stage-1 hook)."""
        import os
        if not os.path.isfile(ckpt_path):
            return
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "evo_net" in payload:
            self.evo_net.load_state_dict(payload["evo_net"], strict=True)
            if "radar_proj" in payload and not isinstance(self.radar_proj, nn.Identity):
                self.radar_proj.load_state_dict(payload["radar_proj"], strict=True)
        elif isinstance(payload, dict):
            evo_sd = {k[len("evo_net."):]: v for k, v in payload.items() if k.startswith("evo_net.")}
            proj_sd = {k[len("radar_proj."):]: v for k, v in payload.items() if k.startswith("radar_proj.")}
            if evo_sd:
                self.evo_net.load_state_dict(evo_sd, strict=True)
            if proj_sd and not isinstance(self.radar_proj, nn.Identity):
                self.radar_proj.load_state_dict(proj_sd, strict=True)

    def set_evo_frozen(self, frozen: bool = True) -> None:
        """Freeze or unfreeze the entire Evolution_Network + radar_proj."""
        self.freeze_evo = bool(frozen)
        for mod in (self.radar_proj, self.evo_net):
            for p in mod.parameters():
                p.requires_grad_(not self.freeze_evo)
            if self.freeze_evo:
                mod.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_evo:
            self.radar_proj.eval()
            self.evo_net.eval()
        if self.use_cascade_head:
            if self.frozen_backbone:
                self.radar_3d_enc.eval()
                self.gen_enc.eval()
                self.nwp_htfm_projector.eval()
                self.gen_dec.eval()
            for k in self.frozen_tiers:
                self.cascade_heads[k].eval()
        return self

    def set_cascade_stage(self, active_tier: int) -> list[nn.Parameter]:
        """Configure stage-by-stage freezing for cascaded threshold training.

        * active_tier == 0 (0.1 mm): freeze EvoNet; train generative backbone + head[0].
        * active_tier >= 1 (0.5..8.0 mm): freeze EvoNet + generative backbone + heads[0..k-1];
          train ONLY cascade_heads[active_tier] (~0.11M params).
        """
        assert self.use_cascade_head, "set_cascade_stage requires use_cascade_head=True"
        self.set_evo_frozen(True)
        for p in self.parameters():
            p.requires_grad_(False)

        if active_tier == 0:
            self.frozen_backbone = False
            self.frozen_tiers = set(range(1, len(self.cascade_heads)))
            for mod in (
                self.radar_3d_enc,
                self.gen_enc,
                self.nwp_htfm_projector,
                self.gen_dec,
                self.cascade_heads[0],
            ):
                for p in mod.parameters():
                    p.requires_grad_(True)
        else:
            self.frozen_backbone = True
            self.frozen_tiers = set(i for i in range(len(self.cascade_heads)) if i != active_tier)
            for p in self.cascade_heads[active_tier].parameters():
                p.requires_grad_(True)

        self.train()
        return [p for p in self.parameters() if p.requires_grad]

    def _extract_radar_3d(self, x_radar: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
        t_in = x_radar.shape[1]
        r_last = x_radar[:, -1]
        r_mean = x_radar[:, -min(3, t_in):].mean(dim=1)
        r_diff = r_last - x_radar[:, max(0, t_in - 4)]
        raw = torch.cat([r_last, r_mean, r_diff], dim=1)
        if pad_h > 0 or pad_w > 0:
            raw = F.pad(raw, (0, pad_w, 0, pad_h), mode="replicate")
        return raw

    def _extract_nwp_phys_full(
        self, x_nwp_pad: torch.Tensor, active_mask: torch.Tensor
    ) -> torch.Tensor:
        evol_idx = self.nwp_htfm_projector.nwp_encoder.evol_indices
        if len(evol_idx) == x_nwp_pad.shape[2]:
            nwp0 = x_nwp_pad[:, 0]
            nwp1 = x_nwp_pad[:, -1]
        else:
            idx = torch.tensor(evol_idx, device=x_nwp_pad.device, dtype=torch.long)
            nwp0 = x_nwp_pad[:, 0].index_select(dim=1, index=idx)
            nwp1 = x_nwp_pad[:, -1].index_select(dim=1, index=idx)
        return torch.cat([nwp0, nwp1 - nwp0], dim=1) * active_mask

    @staticmethod
    def reconstruct_cascade_mm(
        cum_probs: list[torch.Tensor],
        cal_thresholds: torch.Tensor,
        rain_thresholds: tuple[float, ...] = CASCADE_THRESHOLDS,
    ) -> torch.Tensor:
        """Lossless monotonic piecewise-continuous mm reconstruction.

        Guarantees ``(pred_mm >= rain_thresholds[k])`` is bit-exact identical to
        ``(P_0 >= t_0) & ... & (P_k >= t_k)`` while remaining smooth within every bin.
        """
        n_tiers = len(rain_thresholds)
        ts = [float(cal_thresholds[k].item()) for k in range(n_tiers)]
        passes: list[torch.Tensor] = []
        for k in range(n_tiers):
            cur = cum_probs[k] >= ts[k]
            passes.append(cur if k == 0 else (passes[-1] & cur))

        # Below 0.1 mm: smooth [0, 0.099)
        y = 0.099 * (cum_probs[0] / max(ts[0], 1e-4)).clamp(0.0, 1.0)
        for k in range(n_tiers - 1):
            lo, hi = rain_thresholds[k], rain_thresholds[k + 1]
            frac = (cum_probs[k + 1] / max(ts[k + 1], 1e-4)).clamp(0.0, 1.0)
            in_bin = lo + 0.99 * (hi - lo) * frac
            y = torch.where(passes[k], in_bin, y)
        # Highest tier (>= 8.0 mm): smooth [8.0, 15.9]
        top_lo = rain_thresholds[-1]
        top_frac = ((cum_probs[-1] - ts[-1]) / max(1.0 - ts[-1], 1e-4)).clamp(0.0, 1.0)
        y = torch.where(passes[-1], top_lo + 7.9 * top_frac, y)
        return y.unsqueeze(2)

    def forward_cascade(
        self,
        x_radar: torch.Tensor,
        x_nwp: Optional[torch.Tensor] = None,
        max_tier: Optional[int] = None,
    ) -> dict[str, object]:
        """Forward pass exposing per-tier conditional logits, cumulative probs, and aux log-rain."""
        assert self.use_cascade_head, "forward_cascade requires use_cascade_head=True"
        x_nwp = self._check_shapes(x_radar, x_nwp)
        b, t_in, c_r, h, w = x_radar.shape

        h_pad = max(32, int(math.ceil(h / 32.0)) * 32)
        w_pad = max(32, int(math.ceil(w / 32.0)) * 32)
        pad_h = h_pad - h
        pad_w = w_pad - w
        if pad_h > 0 or pad_w > 0:
            t_nwp, c_nwp = x_nwp.shape[1], x_nwp.shape[2]
            x_nwp_pad = F.pad(
                x_nwp.reshape(b * t_nwp, c_nwp, h, w),
                (0, pad_w, 0, pad_h),
                mode="replicate",
            ).reshape(b, t_nwp, c_nwp, h_pad, w_pad)
        else:
            x_nwp_pad = x_nwp

        # 1. Frozen Evolution Network
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_evo):
            x_flat = x_radar.reshape(b * t_in, c_r, h, w)
            input_frames = self.radar_proj(x_flat).reshape(b, t_in, h, w)
            if pad_h > 0 or pad_w > 0:
                input_frames = F.pad(input_frames, (0, pad_w, 0, pad_h), mode="replicate")
            intensity, motion = self.evo_net(input_frames)
            motion_ = motion.reshape(b, self.out_len, 2, h_pad, w_pad)
            intensity_ = intensity.reshape(b, self.out_len, 1, h_pad, w_pad)
            series = []
            last_frame = input_frames[:, -1:, :, :]
            grid = make_grid(last_frame)
            for i in range(self.out_len):
                last_frame = warp(
                    last_frame, motion_[:, i], grid, mode=self.warp_mode, padding_mode="border"
                )
                last_frame = last_frame + intensity_[:, i]
                series.append(last_frame)
            evo_result = torch.cat(series, dim=1)
            if self.evo_scale != 1.0:
                evo_result = evo_result / self.evo_scale

        radar_3d_raw = self._extract_radar_3d(x_radar, pad_h, pad_w)

        # 2. Generative backbone (frozen after Stage 2.1)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen_backbone):
            radar_3d_feat = self.radar_3d_enc(radar_3d_raw)
            evo_feature = self.gen_enc(torch.cat([input_frames, evo_result, radar_3d_feat], dim=1))
            use_det = self.eval_deterministic and (not self.training)
            pert = self.nwp_htfm_projector(
                x_nwp_pad, batch_size=b, spatial_hw=(h_pad, w_pad), deterministic=use_det
            )
            self.last_pert = pert
            feature = torch.cat([evo_feature, pert.z_latent], dim=1)
            dec_feat = self.gen_dec.forward_features(feature, evo_result)
            aux_log = self.gen_dec.conv_img(dec_feat)

        nwp_phys_full = self._extract_nwp_phys_full(x_nwp_pad, pert.nwp_active_mask)

        # 3. Cascaded conditional tier heads
        stop_k = (len(self.cascade_heads) - 1) if max_tier is None else min(max_tier, len(self.cascade_heads) - 1)
        cond_logits: list[torch.Tensor] = []
        cond_probs: list[torch.Tensor] = []
        cum_probs: list[torch.Tensor] = []

        for k in range(stop_k + 1):
            tier_grad = torch.is_grad_enabled() and (k not in self.frozen_tiers)
            with torch.set_grad_enabled(tier_grad):
                if k == 0:
                    logit_k = self.cascade_heads[0](
                        dec_feat, evo_result, radar_3d_raw, nwp_phys_full, pert.clock_emb
                    )
                    q_k = torch.sigmoid(logit_k)
                    p_k = q_k
                else:
                    logit_k = self.cascade_heads[k](
                        dec_feat.detach(),
                        evo_result.detach(),
                        radar_3d_raw,
                        nwp_phys_full,
                        pert.clock_emb.detach(),
                        prev_prob=cum_probs[-1].detach(),
                        prev_cond_prob=cond_probs[-1].detach(),
                    )
                    q_k = torch.sigmoid(logit_k)
                    p_k = cum_probs[-1].detach() * q_k
            cond_logits.append(logit_k)
            cond_probs.append(q_k)
            cum_probs.append(p_k)

        if pad_h > 0 or pad_w > 0:
            cond_logits = [t[:, :, :h, :w] for t in cond_logits]
            cond_probs = [t[:, :, :h, :w] for t in cond_probs]
            cum_probs = [t[:, :, :h, :w] for t in cum_probs]
            aux_log = aux_log[:, :, :h, :w]

        return {
            "cond_logits": cond_logits,
            "cond_probs": cond_probs,
            "cum_probs": cum_probs,
            "aux_log": aux_log,
        }

    def forward_evo(
        self,
        x_radar: torch.Tensor,
        use_intensity: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run only the Evolution_Network (for Stage 1a flow-only / Stage 1b residual training)."""
        b, t_in, c_r, h, w = x_radar.shape
        x_flat = x_radar.reshape(b * t_in, c_r, h, w)
        input_frames = self.radar_proj(x_flat).reshape(b, t_in, h, w)

        h_pad = max(32, int(math.ceil(h / 32.0)) * 32)
        w_pad = max(32, int(math.ceil(w / 32.0)) * 32)
        pad_h = h_pad - h
        pad_w = w_pad - w
        input_pad = (
            F.pad(input_frames, (0, pad_w, 0, pad_h), mode="replicate")
            if (pad_h > 0 or pad_w > 0)
            else input_frames
        )

        intensity, motion = self.evo_net(input_pad)
        motion_ = motion.reshape(b, self.out_len, 2, h_pad, w_pad)
        intensity_ = intensity.reshape(b, self.out_len, 1, h_pad, w_pad)

        series = []
        last_frame = input_pad[:, -1:, :, :]
        grid = make_grid(last_frame)
        for i in range(self.out_len):
            prev_frame = last_frame.detach() if (self.detach_warp and i > 0) else last_frame
            last_frame = warp(
                prev_frame,
                motion_[:, i],
                grid,
                mode=self.warp_mode,
                padding_mode="border",
            )
            if use_intensity:
                last_frame = last_frame + intensity_[:, i]
            series.append(last_frame)
        evo_result = torch.cat(series, dim=1)

        if pad_h > 0 or pad_w > 0:
            evo_crop = evo_result[:, :, :h, :w]
            motion_crop = motion_[:, :, :, :h, :w]
            intensity_crop = intensity_[:, :, :, :h, :w]
        else:
            evo_crop = evo_result
            motion_crop = motion_
            intensity_crop = intensity_

        pred_mm = floor_at_zero(torch.expm1(evo_crop.unsqueeze(2).clamp(-10.0, 6.0)))
        hist_mm = floor_at_zero(torch.expm1(input_frames.unsqueeze(2).clamp(-10.0, 6.0)))
        return {
            "pred_mm": pred_mm,
            "hist_mm": hist_mm,
            "motion": motion_crop,
            "intensity": intensity_crop,
            "evo_log": evo_crop,
        }

    def _run_evo_rollout(
        self,
        input_frames: torch.Tensor,
        h_pad: int,
        w_pad: int,
        use_intensity: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """带步间 stop-gradient 的半拉格朗日演化（对齐 Nature 2023 Fig.1c / Eq.4）。"""
        b = input_frames.shape[0]
        intensity, motion = self.evo_net(input_frames)
        motion_ = motion.reshape(b, self.out_len, 2, h_pad, w_pad)
        intensity_ = intensity.reshape(b, self.out_len, 1, h_pad, w_pad)

        advect_series = []
        evo_series = []
        evo_frame = input_frames[:, -1:, :, :]
        grid = make_grid(evo_frame)
        for i in range(self.out_len):
            # 步间 detach：阻断 10 步 grid_sample 连续反传引起的光流梯度振荡与过拟合
            prev_frame = evo_frame.detach() if (self.detach_warp and i > 0) else evo_frame
            advect_t = warp(
                prev_frame,
                motion_[:, i],
                grid,
                mode=self.warp_mode,
                padding_mode="border",
            )
            advect_series.append(advect_t)
            evo_frame = advect_t + intensity_[:, i] if use_intensity else advect_t
            evo_series.append(evo_frame)

        advect_result = torch.cat(advect_series, dim=1)
        evo_result = torch.cat(evo_series, dim=1)
        if self.evo_scale != 1.0:
            advect_result = advect_result / self.evo_scale
            evo_result = evo_result / self.evo_scale
        return advect_result, evo_result, motion_, intensity_

    def _decode_single(
        self,
        evo_feature: torch.Tensor,
        evo_result: torch.Tensor,
        x_nwp_pad: torch.Tensor,
        h: int,
        w: int,
        h_pad: int,
        w_pad: int,
        use_det: bool,
    ) -> torch.Tensor:
        b = evo_feature.shape[0]
        pert = self.nwp_htfm_projector(
            x_nwp_pad, batch_size=b, spatial_hw=(h_pad, w_pad), deterministic=use_det
        )
        self.last_pert = pert

        feature = torch.cat([evo_feature, pert.z_latent], dim=1)
        evo_cond = evo_result
        if self.use_z_lead and self.z_lead_to_evo is not None:
            zl = pert.z_lead.reshape(
                b * self.out_len, -1, pert.z_lead.shape[-2], pert.z_lead.shape[-1]
            )
            zl_up = F.interpolate(
                self.z_lead_to_evo(zl), size=(h_pad, w_pad), mode="bilinear", align_corners=False
            ).reshape(b, self.out_len, h_pad, w_pad)
            evo_cond = evo_result + zl_up

        gen_result = self.gen_dec(feature, evo_cond)
        if h_pad > h or w_pad > w:
            gen_result = gen_result[:, :, :h, :w]
        return floor_at_zero(torch.expm1(gen_result.unsqueeze(2).clamp(-10.0, 6.0)))

    def _decode_train_or_eval(
        self,
        evo_feature: torch.Tensor,
        evo_result: torch.Tensor,
        x_nwp_pad: torch.Tensor,
        h: int,
        w: int,
        h_pad: int,
        w_pad: int,
    ) -> torch.Tensor:
        if self.training or self.eval_deterministic or self.eval_ensemble_k <= 1:
            use_det = self.eval_deterministic and (not self.training)
            return self._decode_single(
                evo_feature, evo_result, x_nwp_pad, h, w, h_pad, w_pad, use_det=use_det
            )

        # 验证期固定种子 K 成员集合均值：与训练噪声分布完全对齐，且跨 epoch 完全可复现
        devices = [evo_feature.device] if evo_feature.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.eval_seed)
            preds = [
                self._decode_single(
                    evo_feature, evo_result, x_nwp_pad, h, w, h_pad, w_pad, use_det=False
                )
                for _ in range(self.eval_ensemble_k)
            ]
        return torch.stack(preds, dim=0).mean(dim=0)

    def forward(
        self,
        x_radar: torch.Tensor,
        x_nwp: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if self.use_cascade_head:
            out = self.forward_cascade(x_radar, x_nwp, max_tier=None)
            self.last_cum_probs = torch.stack(out["cum_probs"], dim=2)
            return self.reconstruct_cascade_mm(
                out["cum_probs"], self.cascade_cal_thresholds, self.cascade_thresholds
            )

        x_nwp = self._check_shapes(x_radar, x_nwp)

        b, t_in, c_r, h, w = x_radar.shape

        # Pad both radar and NWP identically to a multiple of 32 (>= 32)
        h_pad = max(32, int(math.ceil(h / 32.0)) * 32)
        w_pad = max(32, int(math.ceil(w / 32.0)) * 32)
        pad_h = h_pad - h
        pad_w = w_pad - w
        if pad_h > 0 or pad_w > 0:
            t_nwp, c_nwp = x_nwp.shape[1], x_nwp.shape[2]
            x_nwp_pad = F.pad(
                x_nwp.reshape(b * t_nwp, c_nwp, h, w),
                (0, pad_w, 0, pad_h),
                mode="replicate",
            ).reshape(b, t_nwp, c_nwp, h_pad, w_pad)
        else:
            x_nwp_pad = x_nwp

        # 1. Evolution Network + iterative semi-Lagrangian advection (with step-wise detach)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_evo):
            x_flat = x_radar.reshape(b * t_in, c_r, h, w)
            input_frames = self.radar_proj(x_flat).reshape(b, t_in, h, w)
            if pad_h > 0 or pad_w > 0:
                input_frames = F.pad(input_frames, (0, pad_w, 0, pad_h), mode="replicate")
            _, evo_result, _, _ = self._run_evo_rollout(input_frames, h_pad, w_pad, use_intensity=True)

        # 2. Generative Network with NWP-HTFM Perturbation replacing Noise_Projector
        evo_feature = self.gen_enc(torch.cat([input_frames, evo_result], dim=1))
        return self._decode_train_or_eval(
            evo_feature, evo_result, x_nwp_pad, h, w, h_pad, w_pad
        )

    def forward_with_aux(
        self,
        x_radar: torch.Tensor,
        x_nwp: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Decoupled forward returning pred_mm plus Evolution_Network physical aux fields.

        Produces bit-identical ``pred_mm`` to ``forward()`` while exposing:
          * ``advect_mm``: pure semi-Lagrangian warp sequence (NowcastNet loss part 1)
          * ``evo_mm``: full warp + intensity sequence (NowcastNet loss part 2)
          * ``motion``: 2D optical flow field ``(B, out_len, 2, H, W)`` (loss part 3)
        """
        x_nwp = self._check_shapes(x_radar, x_nwp)
        b, t_in, c_r, h, w = x_radar.shape

        h_pad = max(32, int(math.ceil(h / 32.0)) * 32)
        w_pad = max(32, int(math.ceil(w / 32.0)) * 32)
        pad_h = h_pad - h
        pad_w = w_pad - w
        if pad_h > 0 or pad_w > 0:
            t_nwp, c_nwp = x_nwp.shape[1], x_nwp.shape[2]
            x_nwp_pad = F.pad(
                x_nwp.reshape(b * t_nwp, c_nwp, h, w),
                (0, pad_w, 0, pad_h),
                mode="replicate",
            ).reshape(b, t_nwp, c_nwp, h_pad, w_pad)
        else:
            x_nwp_pad = x_nwp

        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_evo):
            x_flat = x_radar.reshape(b * t_in, c_r, h, w)
            input_frames = self.radar_proj(x_flat).reshape(b, t_in, h, w)
            if pad_h > 0 or pad_w > 0:
                input_frames = F.pad(input_frames, (0, pad_w, 0, pad_h), mode="replicate")
            advect_result, evo_result, motion_, _ = self._run_evo_rollout(
                input_frames, h_pad, w_pad, use_intensity=True
            )

        evo_feature = self.gen_enc(torch.cat([input_frames, evo_result], dim=1))
        pred_mm = self._decode_train_or_eval(
            evo_feature, evo_result, x_nwp_pad, h, w, h_pad, w_pad
        )

        if pad_h > 0 or pad_w > 0:
            advect_crop = advect_result[:, :, :h, :w]
            evo_crop = evo_result[:, :, :h, :w]
            motion_crop = motion_[:, :, :, :h, :w]
        else:
            advect_crop = advect_result
            evo_crop = evo_result
            motion_crop = motion_

        advect_mm = floor_at_zero(torch.expm1(advect_crop.unsqueeze(2).clamp(-10.0, 6.0)))
        evo_mm = floor_at_zero(torch.expm1(evo_crop.unsqueeze(2).clamp(-10.0, 6.0)))
        return {
            "pred_mm": pred_mm,
            "advect_mm": advect_mm,
            "evo_mm": evo_mm,
            "motion": motion_crop,
        }
