"""Official NowcastNet + conventional NWP baseline adapter for radar_nwp_bench.

Used to complete the 2x2 ablation matrix alongside ``nowcastnet`` (pure radar)
and ``nowcastnet_htfm`` (Radar / Radar+NWP):
  * Keeps the exact official NowcastNet Evolution_Network, warp advection,
    Gaussian Noise_Projector, and SPADE Generative_Decoder unchanged.
  * Concatenates the dual-lead NWP slices (analysis + forecast, ``2 * in_nwp_c``)
    directly into ``Generative_Encoder`` alongside ``[input_frames, evo_result]``
    (standard early-concat multimodal fusion, no HTFM random clock).
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from radar_nwp_bench.data.index import NWP_VARS as BENCH_NWP_VARS
from radar_nwp_bench.models import register_model
from radar_nwp_bench.models.base import BasePrecipitationModel
from radar_nwp_bench.models.common import floor_at_zero


# Same 10 core dynamical/thermodynamic NWP variables used by nowcastnet_htfm
DEFAULT_EVOL_VARS: tuple[str, ...] = (
    "CAPE", "DVG200", "DVG850", "DVG925", "KI",
    "PWAT", "TTdMean74", "WS500", "WS700", "WS925",
)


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
    ) -> None:
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            spectral_norm(
                nn.Conv2d(in_channels, mid_channels, kernel_size=kernel, padding=kernel // 2)
            ),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            spectral_norm(
                nn.Conv2d(mid_channels, out_channels, kernel_size=kernel, padding=kernel // 2)
            ),
        )
        self.single_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            spectral_norm(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2)
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x) + self.single_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int = 3) -> None:
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, kernel),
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
    ) -> None:
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(
                in_channels, out_channels, kernel=kernel, mid_channels=in_channels // 2
            )
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels, kernel)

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
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.inc = DoubleConv(n_channels, base_c)
        self.down1 = Down(base_c * 1, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor)

        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c * 1, bilinear)
        self.outc = OutConv(base_c * 1, n_classes)
        self.gamma = nn.Parameter(torch.zeros(1, n_classes, 1, 1), requires_grad=True)

        self.up1_v = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2_v = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3_v = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4_v = Up(base_c * 2, base_c * 1, bilinear)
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
    def __init__(self, n_channels: int, base_c: int = 64) -> None:
        super().__init__()
        self.inc = DoubleConv(n_channels, base_c, kernel=3)
        self.down1 = Down(base_c * 1, base_c * 2, 3)
        self.down2 = Down(base_c * 2, base_c * 4, 3)
        self.down3 = Down(base_c * 4, base_c * 8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inc(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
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

    def forward(self, x: torch.Tensor, evo: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = self.head_0(x, evo)
        x = self.up(x)
        x = self.G_middle_0(x, evo)
        x = self.G_middle_1(x, evo)
        x = self.up(x)
        x = self.up_0(x, evo)
        x = self.up(x)
        x = self.up_1(x, evo)
        x = self.up_2(x, evo)
        return self.conv_img(F.leaky_relu(x, 2e-1))


class ProjBlock(nn.Module):
    def __init__(self, in_channel: int, out_channel: int) -> None:
        super().__init__()
        self.one_conv = spectral_norm(
            nn.Conv2d(in_channel, out_channel - in_channel, kernel_size=1, padding=0)
        )
        self.double_conv = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=1)),
            nn.ReLU(),
            spectral_norm(nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.one_conv(x)], dim=1) + self.double_conv(x)


class Noise_Projector(nn.Module):
    def __init__(self, input_length: int) -> None:
        super().__init__()
        self.input_length = input_length
        self.conv_first = spectral_norm(
            nn.Conv2d(self.input_length, self.input_length * 2, kernel_size=3, padding=1)
        )
        self.L1 = ProjBlock(self.input_length * 2, self.input_length * 4)
        self.L2 = ProjBlock(self.input_length * 4, self.input_length * 8)
        self.L3 = ProjBlock(self.input_length * 8, self.input_length * 16)
        self.L4 = ProjBlock(self.input_length * 16, self.input_length * 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_first(x)
        x = self.L1(x)
        x = self.L2(x)
        x = self.L3(x)
        x = self.L4(x)
        return x


@register_model("nowcastnet_nwp")
class NowcastNetNWPModel(BasePrecipitationModel):
    """Official NowcastNet baseline with conventional dual-lead NWP concatenation."""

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
        eval_seed: int = 0,
        use_core_10_vars: bool = True,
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
        self.eval_seed = eval_seed
        self.use_core_10_vars = use_core_10_vars

        avail = tuple(BENCH_NWP_VARS)[:in_nwp_c]
        if use_core_10_vars and all(v in avail for v in DEFAULT_EVOL_VARS):
            self.evol_indices: tuple[int, ...] = tuple(avail.index(v) for v in DEFAULT_EVOL_VARS)
        else:
            self.evol_indices = tuple(range(in_nwp_c))
        nwp_used_c = len(self.evol_indices)

        if in_radar_c > 1:
            self.radar_proj = nn.Conv2d(in_radar_c, 1, kernel_size=1)
            nn.init.constant_(self.radar_proj.weight, 1.0 / in_radar_c)
            nn.init.zeros_(self.radar_proj.bias)
        else:
            self.radar_proj = nn.Identity()

        gen_enc_in = in_len + out_len + 2 * nwp_used_c
        opt = SimpleNamespace(
            ngf=ngf,
            ic_feature=ngf * 10,
            evo_ic=out_len,
            gen_oc=out_len,
        )
        self.evo_net = Evolution_Network(in_len, out_len, base_c=evo_base_c)
        self.gen_enc = Generative_Encoder(gen_enc_in, base_c=ngf)
        self.gen_dec = Generative_Decoder(opt)
        self.proj = Noise_Projector(ngf)

    def _sample_noise(
        self, batch: int, h32: int, w32: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        shape = (batch, self.ngf, h32, w32)
        if self.training:
            return torch.randn(shape, device=device, dtype=dtype)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.eval_seed)
        return torch.randn(shape, generator=gen, dtype=dtype).to(device=device)

    def forward(
        self,
        x_radar: torch.Tensor,
        x_nwp: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        x_nwp = self._check_shapes(x_radar, x_nwp)

        b, t_in, c_r, h, w = x_radar.shape
        x_flat = x_radar.reshape(b * t_in, c_r, h, w)
        input_frames = self.radar_proj(x_flat).reshape(b, t_in, h, w)

        if len(self.evol_indices) == x_nwp.shape[2]:
            nwp0 = x_nwp[:, 0]
            nwp1 = x_nwp[:, -1]
        else:
            idx = torch.tensor(self.evol_indices, device=x_nwp.device, dtype=torch.long)
            nwp0 = x_nwp[:, 0].index_select(dim=1, index=idx)
            nwp1 = x_nwp[:, -1].index_select(dim=1, index=idx)
        nwp_pair = torch.cat([nwp0, nwp1], dim=1)  # (B, 2*nwp_used_c, H, W)

        h_pad = max(32, int(math.ceil(h / 32.0)) * 32)
        w_pad = max(32, int(math.ceil(w / 32.0)) * 32)
        pad_h = h_pad - h
        pad_w = w_pad - w
        if pad_h > 0 or pad_w > 0:
            input_frames = F.pad(input_frames, (0, pad_w, 0, pad_h), mode="replicate")
            nwp_pair = F.pad(nwp_pair, (0, pad_w, 0, pad_h), mode="replicate")

        # 1. Official Evolution Network + semi-Lagrangian warp
        intensity, motion = self.evo_net(input_frames)
        motion_ = motion.reshape(b, self.out_len, 2, h_pad, w_pad)
        intensity_ = intensity.reshape(b, self.out_len, 1, h_pad, w_pad)

        series = []
        last_frame = input_frames[:, -1:, :, :]
        grid = make_grid(last_frame)
        for i in range(self.out_len):
            last_frame = warp(
                last_frame,
                motion_[:, i],
                grid,
                mode=self.warp_mode,
                padding_mode="border",
            )
            last_frame = last_frame + intensity_[:, i]
            series.append(last_frame)
        evo_result = torch.cat(series, dim=1)

        if self.evo_scale != 1.0:
            evo_result = evo_result / self.evo_scale

        # 2. Generative Network with conventional NWP concat + Gaussian Noise_Projector
        evo_feature = self.gen_enc(torch.cat([input_frames, evo_result, nwp_pair], dim=1))

        noise = self._sample_noise(
            b, h_pad // 32, w_pad // 32, device=x_radar.device, dtype=x_radar.dtype
        )
        noise_feature = F.pixel_shuffle(self.proj(noise), upscale_factor=4)

        feature = torch.cat([evo_feature, noise_feature], dim=1)
        gen_result = self.gen_dec(feature, evo_result)

        if pad_h > 0 or pad_w > 0:
            gen_result = gen_result[:, :, :h, :w]

        log_mm = gen_result.unsqueeze(2)
        return floor_at_zero(torch.expm1(log_mm.clamp(-10.0, 6.0)))
