#!/usr/bin/env python3
"""Decoupled Stage-2 GAN + EMA + Adaptive D_lr training for pure continuous nowcastnet_htfm.

Strictly keeps:
  * Pretrained Evolution_Network (``evo_pretrained.pt``) 100% frozen (``freeze_evo=True``).
  * Pure continuous rainfall generator (``use_cascade_head=False`` — NO classification head,
    NO threshold calibration!).
  * Decoupled ``TemporalPatchDiscriminator`` (Hinge GAN + lazy R1 penalty + NowcastNet
    pooled grid-cell regularizer + ``BalancedExtremePrecipLoss``).
  * Generator EMA (``decay=0.995``) lagging smoothly behind Discriminator updates.
  * Adaptive ``D_lr`` balancing every epoch (slow down D when D dominates; speed up D
    when D lags behind G) + full per-epoch logging of ``d_loss``, ``g_adv``, ``d_real``,
    ``d_fake``, ``train_loss``, ``val_loss``, and ``val CSI``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.nowcastnet_htfm.discriminator import (
    TemporalPatchDiscriminator,
    hinge_d_loss,
    hinge_g_loss,
    pooled_grid_cell_loss,
)
from models.nowcastnet_htfm.model import NowcastNetHTFMModel
from models.nowcastnet_htfm.nowcastnet_loss import NowcastNetPhysicalLoss, log_space_soft_csi_loss
from radar_nwp_bench.ablation import MODE_FULL, MODE_NO_NWP, apply_ablation, resolve_mode
from radar_nwp_bench.data import NWPAlignment, RadarNWPDataset, build_dataloader
from radar_nwp_bench.data.transforms import NWP_PIPELINE_VERSION
from radar_nwp_bench.models.common import BalancedExtremePrecipLoss

VAL_THRESHOLDS = (0.1, 0.5, 1.0, 2.0, 4.0)
VAL_REPORT_THRESHOLDS = (0.1, 0.5, 1.0, 2.0, 4.0, 8.0)


def extreme_tail_pinball_loss(
    pred_mm: torch.Tensor,
    target_mm: torch.Tensor,
    min_mm: float = 2.0,
    max_excess: float = 14.0,
    tau: float = 0.65,
) -> torch.Tensor:
    """Smooth continuous heavy-tail Pinball loss above min_mm (zero on dry/light pixels)."""
    p = pred_mm.clamp_min(0.0)
    t = target_mm.clamp_min(0.0)
    w = (t - min_mm).clamp(0.0, max_excess)
    diff_log = torch.log1p(t) - torch.log1p(p)
    err = 2.0 * torch.where(diff_log >= 0.0, tau * diff_log, (1.0 - tau) * (-diff_log))
    return (w * err).sum() / (w.sum() + 50.0)


class GeneratorEMA:
    """EMA over trainable generator parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.steps = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self._backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        self._backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                self._backup[name] = p.detach().clone()
                p.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self._backup:
                p.copy_(self._backup[name])
        self._backup = {}


@torch.no_grad()
def extract_hist_cond(model: NowcastNetHTFMModel, x_radar: torch.Tensor) -> torch.Tensor:
    """Shared frozen history conditioning map (B, T_in, H, W) in log-rainfall space."""
    b, t_in, c_r, h, w = x_radar.shape
    return model.radar_proj(x_radar.reshape(b * t_in, c_r, h, w)).reshape(b, t_in, h, w).detach()


@torch.no_grad()
def evaluate_generator(
    model: NowcastNetHTFMModel,
    val_loader,
    device: torch.device,
    criterion: BalancedExtremePrecipLoss,
    mode: str,
) -> dict[str, float]:
    model.eval()
    hits = {t: 0.0 for t in VAL_REPORT_THRESHOLDS}
    misses = {t: 0.0 for t in VAL_REPORT_THRESHOLDS}
    fas = {t: 0.0 for t in VAL_REPORT_THRESHOLDS}
    losses: list[float] = []

    for batch in val_loader:
        x_r = batch["x_radar"].to(device)
        x_n = batch["x_nwp"].to(device)
        y = batch["y_rain"].to(device).clamp_min(0.0)
        if mode != MODE_FULL:
            x_n = apply_ablation(x_n, mode)
        x_n_model = None if mode == MODE_NO_NWP else x_n

        pred = model(x_r, x_n_model).clamp_min(0.0)
        losses.append(float(criterion(pred, y).item()))
        for thr in VAL_REPORT_THRESHOLDS:
            pm = pred >= thr
            tm = y >= thr
            hits[thr] += float((pm & tm).sum().item())
            misses[thr] += float((~pm & tm).sum().item())
            fas[thr] += float((pm & ~tm).sum().item())

    out: dict[str, float] = {"val_loss": float(np.mean(losses)) if losses else float("nan")}
    csis = {}
    for thr in VAL_REPORT_THRESHOLDS:
        h, m, f = hits[thr], misses[thr], fas[thr]
        csi = h / (h + m + f) if (h + m + f) > 0 else 0.0
        bias = (h + f) / (h + m) if (h + m) > 0 else 0.0
        pod = h / (h + m) if (h + m) > 0 else 0.0
        csis[thr] = csi
        out[f"pod_{thr:.1f}"] = pod
        out[f"csi_{thr:.1f}"] = csi
        out[f"bias_{thr:.1f}"] = bias
    out["csi_mean"] = float(np.mean([csis[t] for t in VAL_THRESHOLDS]))
    out["csi_mean_6"] = float(np.mean([csis[t] for t in VAL_REPORT_THRESHOLDS]))
    out["csi_score_8mm"] = float(out["csi_mean"] + 0.35 * csis[8.0])
    out["csi_heavy"] = float(np.mean([csis[t] for t in (0.5, 1.0, 2.0, 4.0)]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--packed", action="store_true")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--evo-ckpt", default=None, help="optional pretrained Evolution_Network checkpoint")
    ap.add_argument("--freeze-evo", action="store_true", help="freeze Evolution_Network (default: end-to-end)")
    ap.add_argument("--use-z-lead", action="store_true", help="connect pert.z_lead into SPADE condition")
    ap.add_argument("--keep-spatial-mean", action="store_true", help="preserve full spatial NWP mean")
    ap.add_argument(
        "--init-g-ckpt",
        default=None,
        help="optional warm-start generator checkpoint",
    )
    ap.add_argument("--no-nwp", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--val-batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--patch-size", type=int, default=128)
    ap.add_argument("--g-lr", type=float, default=2e-4)
    ap.add_argument("--d-lr", type=float, default=4e-5)
    ap.add_argument("--d-lr-min", type=float, default=2e-6)
    ap.add_argument("--d-lr-max", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument(
        "--projector-weight-decay",
        type=float,
        default=1e-2,
        help="weight decay dedicated to nwp_htfm_projector parameters",
    )
    ap.add_argument("--scale-clip", type=float, default=5.0)
    ap.add_argument("--nwp-drop-prob", type=float, default=0.25)
    ap.add_argument("--eps-zero-prob", type=float, default=0.25)
    ap.add_argument("--dropout-p", type=float, default=0.15)
    ap.add_argument("--no-group-norm", action="store_true", help="fallback to BatchNorm2d in Generative_Encoder")
    ap.add_argument(
        "--evo-no-group-norm",
        action="store_true",
        help="fallback to BatchNorm2d in Evolution_Network (for loading legacy BN evo_ckpt)",
    )
    ap.add_argument("--no-detach-warp", action="store_true", help="disable step-wise stop-gradient in warp rollout")
    ap.add_argument("--eval-deterministic", action="store_true", help="use deterministic zero-noise eval instead of K-member ensemble")
    ap.add_argument("--eval-ensemble-k", type=int, default=4)
    ap.add_argument("--eval-seed", type=int, default=1234)
    ap.add_argument("--alpha-csi", type=float, default=0.20)
    ap.add_argument("--tail-csi-weight", type=float, default=0.0, help="extra log1p-space soft CSI weight on (4.0, 8.0) mm")
    ap.add_argument("--tail-reg-weight", type=float, default=0.0, help="extra continuous heavy-tail (>2mm) Pinball regression weight")
    ap.add_argument("--select-include-8mm", action="store_true", help="select best.pt via csi_mean + 0.35*csi_8.0")
    ap.add_argument(
        "--loss-type",
        default="balanced",
        choices=["balanced", "nowcastnet", "nowcastnet_pinball", "nowcastnet_csi"],
        help="balanced | nowcastnet (pure 5-part) | nowcastnet_pinball (Combo A: +Pinball+Mass/p99) | nowcastnet_csi (Combo B: +log-space 6-thr soft CSI)",
    )
    ap.add_argument("--phys-evo-weight", type=float, default=0.25)
    ap.add_argument("--phys-motion-weight", type=float, default=1e-3)
    ap.add_argument("--pinball-tau", type=float, default=0.65)
    ap.add_argument("--mass-weight", type=float, default=0.25)
    ap.add_argument("--phys-csi-weight", type=float, default=0.25)
    ap.add_argument("--adv-weight", type=float, default=0.002)
    ap.add_argument("--adv-weight-min", type=float, default=0.0005)
    ap.add_argument("--adv-warmup-epochs", type=int, default=5)
    ap.add_argument("--pool-weight", type=float, default=0.0)
    ap.add_argument("--d-steps", type=int, default=1, help="D updates per active D step")
    ap.add_argument("--r1-gamma", type=float, default=0.0, help="optional R1 penalty (0 since D uses spectral_norm)")
    ap.add_argument("--r1-every", type=int, default=16)
    ap.add_argument("--d-base-c", type=int, default=32)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--no-ema-for-d", action="store_true", help="feed raw G instead of EMA G to D")
    ap.add_argument("--val-every", type=int, default=4)
    ap.add_argument("--dense-val-until", type=int, default=36, help="validate every 2 epochs up to this epoch")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(line_buffering=True)

    mode = resolve_mode(args.no_nwp, False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = RadarNWPDataset(
        args.data_root,
        packed=args.packed,
        in_len=11,
        out_len=10,
        patch_size=args.patch_size,
        alignment=NWPAlignment.FORECAST,
        random_crop=True,
        split="train",
        blank_nwp=(mode == MODE_NO_NWP),
    )
    val_ds = RadarNWPDataset(
        args.data_root,
        packed=args.packed,
        in_len=11,
        out_len=10,
        patch_size=301,
        alignment=NWPAlignment.FORECAST,
        random_crop=False,
        split="val",
        blank_nwp=(mode == MODE_NO_NWP),
    )
    train_loader = build_dataloader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, seed=args.seed
    )
    val_loader = build_dataloader(
        val_ds, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers, seed=args.seed
    )

    mkwargs: dict = {
        "freeze_evo": bool(args.freeze_evo),
        "use_cascade_head": False,
        "use_z_lead": bool(args.use_z_lead),
        "keep_spatial_mean": bool(args.keep_spatial_mean),
        "scale_clip": float(args.scale_clip),
        "nwp_drop_prob": float(args.nwp_drop_prob),
        "eps_zero_prob": float(args.eps_zero_prob),
        "dropout_p": float(args.dropout_p),
        "use_group_norm": not bool(args.no_group_norm),
        "evo_use_group_norm": not bool(args.evo_no_group_norm),
        "detach_warp": not bool(args.no_detach_warp),
        "eval_deterministic": bool(args.eval_deterministic),
        "eval_ensemble_k": int(args.eval_ensemble_k),
        "eval_seed": int(args.eval_seed),
    }
    if args.evo_ckpt:
        mkwargs["evo_ckpt"] = args.evo_ckpt
    gen = NowcastNetHTFMModel(
        in_radar_c=len(train_ds.radar_vars),
        in_nwp_c=len(train_ds.nwp_vars),
        in_len=11,
        out_len=10,
        ngf=32,
        evo_base_c=32,
        **mkwargs,
    ).to(device)
    gen.nwp_time_len = train_ds.nwp_frames

    if args.init_g_ckpt:
        state = torch.load(args.init_g_ckpt, map_location=device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        gen.load_state_dict(state, strict=True)
        if args.freeze_evo:
            for mod in (gen.radar_proj, gen.evo_net):
                for p in mod.parameters():
                    p.requires_grad_(False)
        print(f"Warm-started G from {args.init_g_ckpt} (freeze_evo={args.freeze_evo})")

    disc = TemporalPatchDiscriminator(in_len=11, out_len=10, base_c=args.d_base_c).to(device)

    g_backbone_params = [
        p for n, p in gen.named_parameters()
        if p.requires_grad and not n.startswith("nwp_htfm_projector.")
    ]
    g_proj_params = [
        p for n, p in gen.named_parameters()
        if p.requires_grad and n.startswith("nwp_htfm_projector.")
    ]
    g_params = g_backbone_params + g_proj_params
    d_params = list(disc.parameters())
    print(
        f"GAN Stage-2 HTFM: G_trainable={sum(p.numel() for p in g_params):,} "
        f"(backbone={sum(p.numel() for p in g_backbone_params):,} wd={args.weight_decay:g}, "
        f"projector={sum(p.numel() for p in g_proj_params):,} wd={args.projector_weight_decay:g}, "
        f"frozen_evo={sum(p.numel() for p in gen.parameters()) - sum(p.numel() for p in g_params):,}) "
        f"| D_params={sum(p.numel() for p in d_params):,} | mode={mode} | device={device} "
        f"| ema_for_d={not args.no_ema_for_d}"
    )

    criterion = BalancedExtremePrecipLoss(alpha_csi=args.alpha_csi)
    if args.loss_type == "nowcastnet":
        phys_criterion = NowcastNetPhysicalLoss(
            evo_weight=args.phys_evo_weight,
            motion_weight=args.phys_motion_weight,
        )
    elif args.loss_type == "nowcastnet_pinball":
        phys_criterion = NowcastNetPhysicalLoss(
            evo_weight=args.phys_evo_weight,
            motion_weight=args.phys_motion_weight,
            pinball_tau=args.pinball_tau,
            mass_weight=args.mass_weight,
            csi_weight=0.0,
        )
    elif args.loss_type == "nowcastnet_csi":
        phys_criterion = NowcastNetPhysicalLoss(
            evo_weight=args.phys_evo_weight,
            motion_weight=args.phys_motion_weight,
            pinball_tau=0.5,
            mass_weight=0.0,
            csi_weight=args.phys_csi_weight,
        )
    else:
        phys_criterion = None
    print(f"GAN Loss Mode: {args.loss_type} (adv_weight={args.adv_weight}, phys_evo_w={args.phys_evo_weight})")
    g_param_groups = []
    if g_backbone_params:
        g_param_groups.append({"params": g_backbone_params, "weight_decay": args.weight_decay})
    if g_proj_params:
        g_param_groups.append({"params": g_proj_params, "weight_decay": args.projector_weight_decay})
    opt_g = torch.optim.AdamW(g_param_groups, lr=args.g_lr, betas=(0.9, 0.999))
    opt_d = torch.optim.AdamW(d_params, lr=args.d_lr, betas=(0.5, 0.999), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_g, T_max=max(args.epochs, 1), eta_min=args.min_lr
    )
    ema = GeneratorEMA(gen, decay=args.ema_decay)

    run_ts = time.strftime("%Y%m%d%H%M%S", time.localtime())
    job_tag = os.environ.get("SLURM_JOB_ID") or f"p{os.getpid()}"
    out_dir = Path(args.out_dir) / f"nowcastnet_htfm_{run_ts}_j{job_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "model": "nowcastnet_htfm",
        "data_root": args.data_root,
        "packed": args.packed,
        "in_len": 11,
        "out_len": 10,
        "patch_size": args.patch_size,
        "alignment": "forecast",
        "no_nwp": args.no_nwp,
        "zero_nwp": False,
        "nwp_vars": None,
        "radar_vars": None,
        "seed": args.seed,
        "model_kwargs": json.dumps(mkwargs),
        "nwp_pipeline_version": NWP_PIPELINE_VERSION,
        "gan_trainer": vars(args),
    }
    (out_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    if args.init_g_ckpt:
        init_m = evaluate_generator(gen, val_loader, device, criterion, mode)
        print(
            f"  [INIT baseline before GAN] val_loss={init_m['val_loss']:.4f} "
            f"csi_mean={init_m['csi_mean']:.4f} "
            f"[0.1={init_m['csi_0.1']:.3f} 0.5={init_m['csi_0.5']:.3f} "
            f"1.0={init_m['csi_1.0']:.3f} 2.0={init_m['csi_2.0']:.3f} 4.0={init_m['csi_4.0']:.3f}]"
        )

    history: list[dict] = []
    best_csi = float("-inf")
    global_step = 0
    adv_scale = 1.0
    adv_min_scale = min(1.0, args.adv_weight_min / max(args.adv_weight, 1e-8))
    d_every = 1  # adaptive D step throttling to prevent D overfitting EMA(G)
    d_loss_hist: list[float] = []
    g_bal_hist: list[float] = []

    for epoch in range(args.epochs):
        gen.train()
        if args.freeze_evo:
            gen.evo_net.eval()
            gen.radar_proj.eval()
        disc.train()
        t0 = time.time()

        # Ramp adversarial weight smoothly after initial G+D warmup, modulated by dynamic adv_scale
        if args.adv_warmup_epochs > 0:
            warmup_f = min(1.0, max(0.0, float(epoch - 1)) / float(max(1, args.adv_warmup_epochs - 1)))
        else:
            warmup_f = 1.0
        cur_adv_w = args.adv_weight * warmup_f * adv_scale

        d_losses, d_reals, d_fakes, r1_vals = [], [], [], []
        g_tots, g_bals, g_pools, g_advs = [], [], [], []

        for batch in train_loader:
            x_r = batch["x_radar"].to(device)
            x_n = batch["x_nwp"].to(device)
            y = batch["y_rain"].to(device).clamp_min(0.0)
            if mode != MODE_FULL:
                x_n = apply_ablation(x_n, mode)
            x_n_model = None if mode == MODE_NO_NWP else x_n

            hist_cond = extract_hist_cond(gen, x_r)
            real_log = torch.log1p(y.squeeze(2))  # (B, 10, H, W)

            # ---------------- 1. Update Discriminator D (paced by adaptive d_every) ----------------
            do_d_step = (global_step % d_every == 0)
            if do_d_step:
                for p in d_params:
                    p.requires_grad_(True)
                if not args.no_ema_for_d:
                    # Feed single stochastic draw from EMA(G) to D (avoid 4x ensemble blur/overhead on every train step)
                    gen.eval()
                    ema.apply_to(gen)
                    orig_eval_k = gen.eval_ensemble_k
                    gen.eval_ensemble_k = 1
                    with torch.no_grad():
                        fake_mm_det = gen(x_r, x_n_model).clamp_min(0.0)
                        fake_log_det = torch.log1p(fake_mm_det.squeeze(2))
                    gen.eval_ensemble_k = orig_eval_k
                    ema.restore(gen)
                    gen.train()
                    if args.freeze_evo:
                        gen.evo_net.eval()
                        gen.radar_proj.eval()
                else:
                    with torch.no_grad():
                        fake_mm_det = gen(x_r, x_n_model).clamp_min(0.0)
                        fake_log_det = torch.log1p(fake_mm_det.squeeze(2))

                for d_it in range(max(1, args.d_steps)):
                    do_r1 = args.r1_gamma > 0.0 and d_it == 0 and (global_step % args.r1_every == 0)
                    real_in = real_log.detach().requires_grad_(do_r1)
                    real_logits = disc(hist_cond, real_in)
                    fake_logits = disc(hist_cond, fake_log_det)
                    loss_d = hinge_d_loss(real_logits, fake_logits)

                    r1_pen = torch.zeros((), device=device)
                    if do_r1:
                        grad_real = torch.autograd.grad(
                            outputs=real_logits.sum(),
                            inputs=real_in,
                            create_graph=True,
                        )[0]
                        r1_pen = 0.5 * args.r1_gamma * grad_real.pow(2).reshape(real_in.shape[0], -1).sum(dim=1).mean()
                        loss_d_total = loss_d + r1_pen * args.r1_every * 0.05
                    else:
                        loss_d_total = loss_d

                    opt_d.zero_grad(set_to_none=True)
                    loss_d_total.backward()
                    torch.nn.utils.clip_grad_norm_(d_params, 1.0)
                    opt_d.step()

                d_losses.append(float(loss_d.item()))
                d_reals.append(float(real_logits.detach().mean().item()))
                d_fakes.append(float(fake_logits.detach().mean().item()))
                if do_r1:
                    r1_vals.append(float(r1_pen.detach().item()))

            # ---------------- 2. Update Generator G ----------------
            for p in d_params:
                p.requires_grad_(False)
            if phys_criterion is not None:
                aux = gen.forward_with_aux(x_r, x_n_model)
                pred_mm = aux["pred_mm"]
                loss_bal, _phys_comp = phys_criterion(
                    pred_mm,
                    y,
                    advect_mm=aux["advect_mm"],
                    evo_mm=aux["evo_mm"],
                    motion=aux["motion"],
                )
                loss_pool = torch.tensor(_phys_comp["pool"], device=device)
            else:
                pred_mm = gen(x_r, x_n_model)
                loss_bal = criterion(pred_mm, y)
                if args.tail_csi_weight > 0.0:
                    loss_bal = loss_bal + args.tail_csi_weight * log_space_soft_csi_loss(
                        pred_mm, y, thresholds=(4.0, 8.0), sharpness=6.0
                    )
                if args.tail_reg_weight > 0.0:
                    loss_bal = loss_bal + args.tail_reg_weight * extreme_tail_pinball_loss(
                        pred_mm, y, min_mm=2.0, max_excess=14.0, tau=0.65
                    )
                loss_pool = pooled_grid_cell_loss(pred_mm, y) if args.pool_weight > 0.0 else torch.zeros((), device=device)

            if cur_adv_w > 0.0:
                fake_log = torch.log1p(pred_mm.clamp_min(0.0).squeeze(2))
                g_fake_logits = disc(hist_cond, fake_log)
                loss_adv = hinge_g_loss(g_fake_logits)
            else:
                loss_adv = torch.zeros((), device=device)

            if phys_criterion is not None:
                loss_g = loss_bal + cur_adv_w * loss_adv
            else:
                loss_g = loss_bal + args.pool_weight * loss_pool + cur_adv_w * loss_adv

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(g_params, 1.0)
            opt_g.step()
            ema.update(gen)

            g_tots.append(float(loss_g.item()))
            g_bals.append(float(loss_bal.item()))
            g_pools.append(float(loss_pool.item()))
            g_advs.append(float(loss_adv.item()))
            global_step += 1

        sec = time.time() - t0
        m_dloss = float(np.mean(d_losses)) if d_losses else float("nan")
        m_dreal = float(np.mean(d_reals)) if d_reals else 0.0
        m_dfake = float(np.mean(d_fakes)) if d_fakes else 0.0
        m_gbal = float(np.mean(g_bals))
        d_gap = m_dreal - m_dfake
        cur_g_lr = float(opt_g.param_groups[0]["lr"])
        cur_d_lr = float(opt_d.param_groups[0]["lr"])

        # Joint D/G trend-coupled adaptive balancing (strictly implementing lab guidance):
        #   1. D converging + G stalled (or D too strong) -> lower d_lr, throttle d_every, lower adv_weight
        #   2. D stalled + G converging (or gap too small) -> raise d_lr, unthrottle d_every
        #   3. Both stalled -> raise d_lr first so D converges and guides G
        #   4. Co-decay ceiling: keep d_lr <= 2.0 * g_lr so D never outruns G late in cosine decay
        d_action = "hold"
        d_lr_cap = min(args.d_lr_max, max(args.d_lr_min, 2.0 * cur_g_lr))
        if epoch >= 2 and len(d_loss_hist) >= 2:
            prev_d = float(np.mean(d_loss_hist[-2:]))
            prev_g = float(np.mean(g_bal_hist[-2:]))
            d_conv = (m_dloss < prev_d - 0.015) or (m_dloss < 0.50) or (d_gap > 1.25)
            d_stall = (m_dloss > 1.05) or (d_gap < 0.25) or (abs(m_dloss - prev_d) <= 0.015 and m_dloss > 0.85)
            g_conv = (m_gbal < prev_g - 0.0008)
            g_stall = not g_conv

            new_d_lr = cur_d_lr
            if (d_conv and g_stall) or m_dloss < 0.45 or d_gap > 1.35:
                new_d_lr = max(args.d_lr_min, cur_d_lr * 0.70)
                adv_scale = max(adv_min_scale, adv_scale * 0.85)
                if m_dloss < 0.50 or d_gap > 1.35:
                    d_every = min(8, d_every * 2)
                d_action = f"Dfast->d={new_d_lr:.1e},ev={d_every},as={adv_scale:.2f}"
            elif (d_stall and g_conv) or d_gap < 0.30:
                new_d_lr = min(d_lr_cap, cur_d_lr * 1.30)
                adv_scale = min(1.0, adv_scale * 1.08)
                d_every = max(1, d_every // 2)
                d_action = f"Dslow->d={new_d_lr:.1e},ev={d_every},as={adv_scale:.2f}"
            elif d_stall and g_stall and m_dloss > 0.85:
                new_d_lr = min(d_lr_cap, cur_d_lr * 1.25)
                d_every = max(1, d_every // 2)
                d_action = f"BothStall->d={new_d_lr:.1e},ev={d_every}"
            else:
                if cur_d_lr > d_lr_cap:
                    new_d_lr = d_lr_cap
                    d_action = f"codecay->d={new_d_lr:.1e}"
                elif adv_scale < 1.0 and 0.55 <= m_dloss <= 0.95 and 0.35 <= d_gap <= 1.15:
                    adv_scale = min(1.0, adv_scale * 1.04)
                    d_action = f"hold_bal(ev={d_every},as={adv_scale:.2f})"
                else:
                    d_action = f"hold_bal(ev={d_every})"
            opt_d.param_groups[0]["lr"] = new_d_lr
        elif cur_d_lr > d_lr_cap:
            opt_d.param_groups[0]["lr"] = d_lr_cap
            d_action = f"cap->{d_lr_cap:.1e}"

        d_loss_hist.append(m_dloss)
        g_bal_hist.append(m_gbal)

        entry: dict = {
            "epoch": epoch,
            "loss": m_gbal,
            "g_total": float(np.mean(g_tots)),
            "g_bal": m_gbal,
            "g_pool": float(np.mean(g_pools)),
            "g_adv": float(np.mean(g_advs)),
            "adv_w": cur_adv_w,
            "adv_scale": adv_scale,
            "d_every": d_every,
            "d_loss": m_dloss,
            "d_real": m_dreal,
            "d_fake": m_dfake,
            "d_gap": d_gap,
            "g_lr": cur_g_lr,
            "d_lr": cur_d_lr,
            "d_action": d_action,
            "seconds": sec,
        }
        print(
            f"[GAN] ep {epoch:02d}: G(bal={entry['g_bal']:.4f} adv={entry['g_adv']:+.3f}*w={cur_adv_w:.4f}) | "
            f"D(loss={m_dloss:.4f} real={m_dreal:+.2f} fake={m_dfake:+.2f} gap={d_gap:.2f}) | "
            f"g_lr={cur_g_lr:.1e} d_lr={cur_d_lr:.1e}({d_action}) ({sec:.1f}s)"
        )

        torch.save(gen.state_dict(), out_dir / "last.pt")

        in_dense = epoch <= args.dense_val_until
        should_val = (
            ((epoch + 1) % 2 == 0) if in_dense else ((epoch + 1) % args.val_every == 0)
        ) or epoch == args.epochs - 1
        if should_val:
            vt0 = time.time()
            sel_key = "csi_score_8mm" if args.select_include_8mm else "csi_mean"
            if in_dense:
                raw_m = evaluate_generator(gen, val_loader, device, criterion, mode)
                ema.apply_to(gen)
                ema_m = evaluate_generator(gen, val_loader, device, criterion, mode)
                use_ema = ema_m[sel_key] >= raw_m[sel_key]
                pick_m = ema_m if use_ema else raw_m
                tag = "EMA" if use_ema else "RAW"
                if not use_ema:
                    ema.restore(gen)
            else:
                ema.apply_to(gen)
                ema_m = evaluate_generator(gen, val_loader, device, criterion, mode)
                raw_m = ema_m
                use_ema = True
                pick_m = ema_m
                tag = "EMA"

            vsec = time.time() - vt0
            entry["val"] = pick_m
            entry["val_raw"] = raw_m
            entry["val_ema"] = ema_m
            entry["val_source"] = tag
            print(
                f"  val ep {epoch:02d} [{tag}]: loss={pick_m['val_loss']:.4f} "
                f"csi_mean={pick_m['csi_mean']:.4f} (raw={raw_m['csi_mean']:.4f} ema={ema_m['csi_mean']:.4f}) "
                f"[0.1={pick_m['csi_0.1']:.3f} 0.5={pick_m['csi_0.5']:.3f} 1.0={pick_m['csi_1.0']:.3f} "
                f"2.0={pick_m['csi_2.0']:.3f} 4.0={pick_m['csi_4.0']:.3f} "
                f"8.0={pick_m['csi_8.0']:.3f}(b={pick_m['bias_8.0']:.2f})] ({vsec:.1f}s)"
            )
            # Only save best.pt after GAN adversarial training is active
            can_save_best = epoch >= args.adv_warmup_epochs or epoch == args.epochs - 1
            cur_sel = pick_m[sel_key]
            if can_save_best and cur_sel > best_csi:
                best_csi = cur_sel
                torch.save(gen.state_dict(), out_dir / "best.pt")
                torch.save(disc.state_dict(), out_dir / "discriminator_best.pt")
                best_meta = {
                    "best_epoch": epoch,
                    "source": tag,
                    "select_metric": sel_key,
                    "best_value": float(best_csi),
                    "val": pick_m,
                }
                (out_dir / "best_meta.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")
                print(f"  * saved best.pt at ep {epoch} ({tag}, {sel_key}={best_csi:.4f})")

            if use_ema:
                ema.restore(gen)

        history.append(entry)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        sched_g.step()

    print(f"artifacts written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
