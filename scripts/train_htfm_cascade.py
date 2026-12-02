#!/usr/bin/env python3
"""Stage-by-stage frozen cascaded threshold training for nowcastnet_htfm + EMA.

Implements the advisor's hierarchical masked freezing curriculum on top of the
pretrained frozen Evolution_Network:
  * Stage 2.1 (0.1 mm): freeze EvoNet; train generative backbone + Head_0.1
    with EMA. Freeze entire backbone + Head_0.1 at best val CSI@0.1.
  * Stage 2.2..2.6 (0.5, 1.0, 2.0, 4.0, 8.0 mm): freeze EvoNet + backbone +
    all previous tier heads; train ONLY CascadeTierHead[k] (~0.11M params)
    using a loose joint mask ``(y >= tau_{k-1}) | (P_{k-1} >= 0.4 * t_{k-1})``
    + Soft-CSI + EMA. Calibrate optimal monotonic decision threshold t_k* on
    val and permanently freeze tier k before advancing to tier k+1.

Outputs a standard benchmark run directory ``runs/nowcastnet_htfm_<ts>`` with
``best.pt``, ``config.json``, ``best_meta.json``, and ``history.json``, 100%
compatible with ``scripts/evaluate.py``.
"""
from __future__ import annotations

import argparse
import copy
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

from models.nowcastnet_htfm.model import CASCADE_THRESHOLDS, NowcastNetHTFMModel
from radar_nwp_bench.ablation import MODE_FULL, MODE_NO_NWP, apply_ablation, resolve_mode
from radar_nwp_bench.data import NWPAlignment, RadarNWPDataset, build_dataloader
from radar_nwp_bench.data.transforms import NWP_PIPELINE_VERSION

# Balanced per-tier positive weights derived from verified BJ conditional priors
TIER_POS_WEIGHTS = (2.0, 2.0, 1.5, 1.5, 2.0, 3.0)
CAND_THRESHOLDS = (
    0.005, 0.008, 0.012, 0.018, 0.025, 0.035, 0.050, 0.070, 0.095,
    0.125, 0.160, 0.200, 0.245, 0.295, 0.350, 0.410, 0.480, 0.560, 0.650,
)


class ActiveParamEMA:
    """Lightweight EMA tracker over only the active trainable parameters of a sub-stage."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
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


def soft_csi_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Differentiable field-level Soft-CSI loss on probabilities in [0, 1]."""
    tp = (prob * target).sum()
    fp = (prob * (1.0 - target)).sum()
    fn = ((1.0 - prob) * target).sum()
    return 1.0 - (tp + eps) / (tp + fp + fn + eps)


@torch.no_grad()
def evaluate_tier_val(
    model: NowcastNetHTFMModel,
    val_loader,
    device: torch.device,
    tier_idx: int,
    mode: str,
) -> dict[str, float]:
    """Stream-scan candidate thresholds for tier_idx on val respecting frozen prior passes."""
    model.eval()
    tau_k = CASCADE_THRESHOLDS[tier_idx]
    prev_ts = [float(model.cascade_cal_thresholds[j].item()) for j in range(tier_idx)]

    hits = np.zeros(len(CAND_THRESHOLDS), dtype=np.float64)
    misses = np.zeros(len(CAND_THRESHOLDS), dtype=np.float64)
    fas = np.zeros(len(CAND_THRESHOLDS), dtype=np.float64)
    fixed05_h = fixed05_m = fixed05_f = 0.0

    for batch in val_loader:
        x_r = batch["x_radar"].to(device)
        x_n = batch["x_nwp"].to(device)
        y = batch["y_rain"].to(device).squeeze(2).clamp_min(0.0)  # (B, 10, H, W)
        if mode != MODE_FULL:
            x_n = apply_ablation(x_n, mode)
        x_n_model = None if mode == MODE_NO_NWP else x_n

        out = model.forward_cascade(x_r, x_n_model, max_tier=tier_idx)
        cum_probs = out["cum_probs"]

        # Monotonic pass from already-frozen previous tiers
        if tier_idx == 0:
            prev_pass = torch.ones_like(y, dtype=torch.bool)
        else:
            prev_pass = cum_probs[0] >= prev_ts[0]
            for j in range(1, tier_idx):
                prev_pass = prev_pass & (cum_probs[j] >= prev_ts[j])

        p_k = cum_probs[tier_idx]
        tm = y >= tau_k

        # Track fixed 0.5 reference
        pm05 = prev_pass & (p_k >= 0.5)
        fixed05_h += float((pm05 & tm).sum().item())
        fixed05_m += float((~pm05 & tm).sum().item())
        fixed05_f += float((pm05 & ~tm).sum().item())

        for ci, tc in enumerate(CAND_THRESHOLDS):
            pm = prev_pass & (p_k >= tc)
            hits[ci] += float((pm & tm).sum().item())
            misses[ci] += float((~pm & tm).sum().item())
            fas[ci] += float((pm & ~tm).sum().item())

    denoms = hits + misses + fas
    csis = np.where(denoms > 0, hits / np.maximum(denoms, 1.0), 0.0)
    best_i = int(np.argmax(csis))
    h, m, f = hits[best_i], misses[best_i], fas[best_i]
    pod = float(h / (h + m)) if (h + m) > 0 else 0.0
    csi = float(csis[best_i])
    bias = float((h + f) / (h + m)) if (h + m) > 0 else 0.0
    far = float(f / (h + f)) if (h + f) > 0 else 0.0
    csi05 = float(fixed05_h / max(fixed05_h + fixed05_m + fixed05_f, 1.0))

    return {
        "best_t": float(CAND_THRESHOLDS[best_i]),
        "csi": csi,
        "pod": pod,
        "bias": bias,
        "far": far,
        "csi_at_0.5": csi05,
    }


@torch.no_grad()
def evaluate_all_tiers_val(
    model: NowcastNetHTFMModel,
    val_loader,
    device: torch.device,
    mode: str,
) -> dict[str, float]:
    """Final full-grid validation using reconstructed continuous mm via model(x_r, x_n)."""
    model.eval()
    hits = {t: 0.0 for t in CASCADE_THRESHOLDS}
    misses = {t: 0.0 for t in CASCADE_THRESHOLDS}
    fas = {t: 0.0 for t in CASCADE_THRESHOLDS}

    for batch in val_loader:
        x_r = batch["x_radar"].to(device)
        x_n = batch["x_nwp"].to(device)
        y = batch["y_rain"].to(device).clamp_min(0.0)
        if mode != MODE_FULL:
            x_n = apply_ablation(x_n, mode)
        x_n_model = None if mode == MODE_NO_NWP else x_n
        pred = model(x_r, x_n_model).clamp_min(0.0)
        for thr in CASCADE_THRESHOLDS:
            pm = pred >= thr
            tm = y >= thr
            hits[thr] += float((pm & tm).sum().item())
            misses[thr] += float((~pm & tm).sum().item())
            fas[thr] += float((pm & ~tm).sum().item())

    out: dict[str, float] = {}
    csis = []
    for thr in CASCADE_THRESHOLDS:
        h, m, f = hits[thr], misses[thr], fas[thr]
        pod = h / (h + m) if (h + m) > 0 else 0.0
        csi = h / (h + m + f) if (h + m + f) > 0 else 0.0
        bias = (h + f) / (h + m) if (h + m) > 0 else 0.0
        out[f"pod_{thr:.1f}"] = pod
        out[f"csi_{thr:.1f}"] = csi
        out[f"bias_{thr:.1f}"] = bias
        if thr <= 4.0:
            csis.append(csi)
    out["csi_mean"] = float(np.mean(csis))
    return out


def snapshot_trainable(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


@torch.no_grad()
def load_snapshot(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    for name, p in model.named_parameters():
        if name in snap:
            p.copy_(snap[name].to(device=p.device, dtype=p.dtype))


def train_one_tier(
    tier_idx: int,
    model: NowcastNetHTFMModel,
    train_loader,
    val_loader,
    device: torch.device,
    mode: str,
    epochs: int,
    lr: float,
    min_lr: float,
    weight_decay: float,
    ema_decay: float,
    val_every: int,
    patience: int,
) -> dict:
    tau_k = CASCADE_THRESHOLDS[tier_idx]
    trainable_params = model.set_cascade_stage(tier_idx)
    n_train = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=min_lr
    )
    ema = ActiveParamEMA(model, decay=ema_decay)
    pw = torch.tensor(TIER_POS_WEIGHTS[tier_idx], device=device, dtype=torch.float32)

    prev_tau = CASCADE_THRESHOLDS[tier_idx - 1] if tier_idx > 0 else 0.0
    prev_t_cal = float(model.cascade_cal_thresholds[tier_idx - 1].item()) if tier_idx > 0 else 0.5
    gate_k = max(0.01, 0.40 * prev_t_cal)

    print(
        f"\n================ Stage 2.{tier_idx + 1}: Tier >= {tau_k:.1f} mm ================\n"
        f"  trainable={n_train:,} / {n_total:,}  epochs={epochs}  lr={lr:.1e}->{min_lr:.1e}  "
        f"wd={weight_decay:.1e}  ema={ema_decay}  pos_w={TIER_POS_WEIGHTS[tier_idx]}  "
        f"mask_gate={(f'(y>={prev_tau})|(P>={gate_k:.2f})' if tier_idx > 0 else 'full_grid')}"
    )

    best_csi = -1.0
    best_t = 0.5
    best_meta: dict = {}
    best_snap: dict[str, torch.Tensor] | None = None
    no_improve = 0
    hist: list[dict] = []

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        l_tot_list, l_bce_list, l_csi_list, mask_fracs = [], [], [], []

        for batch in train_loader:
            x_r = batch["x_radar"].to(device)
            x_n = batch["x_nwp"].to(device)
            y = batch["y_rain"].to(device).squeeze(2).clamp_min(0.0)  # (B, 10, H, W)
            if mode != MODE_FULL:
                x_n = apply_ablation(x_n, mode)
            x_n_model = None if mode == MODE_NO_NWP else x_n

            out = model.forward_cascade(x_r, x_n_model, max_tier=tier_idx)
            logit_k = out["cond_logits"][tier_idx]
            p_k = out["cum_probs"][tier_idx]
            target_k = (y >= tau_k).float()

            if tier_idx == 0:
                loss_bce = F.binary_cross_entropy_with_logits(logit_k, target_k, pos_weight=pw)
                loss_csi = soft_csi_loss(p_k, target_k)
                loss_aux = F.smooth_l1_loss(out["aux_log"], torch.log1p(y))
                loss = loss_bce + 0.5 * loss_csi + 0.15 * loss_aux
                mask_fracs.append(1.0)
            else:
                p_prev = out["cum_probs"][tier_idx - 1].detach()
                mask_k = ((y >= prev_tau) | (p_prev >= gate_k)).float()
                m_sum = mask_k.sum()
                mask_fracs.append(float(mask_k.mean().item()))
                if m_sum.item() > 0.0:
                    bce_map = F.binary_cross_entropy_with_logits(
                        logit_k, target_k, pos_weight=pw, reduction="none"
                    )
                    loss_bce = (bce_map * mask_k).sum() / m_sum
                else:
                    loss_bce = logit_k.sum() * 0.0
                loss_csi = soft_csi_loss(p_k, target_k)
                loss = loss_bce + 0.5 * loss_csi

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            ema.update(model)

            l_tot_list.append(float(loss.item()))
            l_bce_list.append(float(loss_bce.item()))
            l_csi_list.append(float(loss_csi.item()))

        cur_lr = float(optimizer.param_groups[0]["lr"])
        sec = time.time() - t0
        entry = {
            "epoch": epoch,
            "loss": float(np.mean(l_tot_list)),
            "loss_bce": float(np.mean(l_bce_list)),
            "loss_csi": float(np.mean(l_csi_list)),
            "mask_frac": float(np.mean(mask_fracs)),
            "lr": cur_lr,
            "seconds": sec,
        }
        print(
            f"[T{tier_idx}:{tau_k:.1f}] ep {epoch:02d}: loss={entry['loss']:.4f} "
            f"(bce={entry['loss_bce']:.4f} csi={entry['loss_csi']:.4f} mask={entry['mask_frac']*100:.1f}%) "
            f"lr={cur_lr:.2e} ({sec:.1f}s)"
        )

        should_val = (epoch + 1) % val_every == 0 or epoch == epochs - 1
        if should_val:
            vt0 = time.time()
            raw_m = evaluate_tier_val(model, val_loader, device, tier_idx, mode)
            ema.apply_to(model)
            ema_m = evaluate_tier_val(model, val_loader, device, tier_idx, mode)
            use_ema = ema_m["csi"] >= raw_m["csi"]
            pick_m = ema_m if use_ema else raw_m
            tag = "EMA" if use_ema else "RAW"
            if not use_ema:
                ema.restore(model)

            vsec = time.time() - vt0
            entry["val_raw"] = raw_m
            entry["val_ema"] = ema_m
            print(
                f"  val ep {epoch:02d} [{tag}]: CSI@{tau_k:.1f}={pick_m['csi']:.4f} "
                f"(POD={pick_m['pod']:.3f} BIAS={pick_m['bias']:.3f} FAR={pick_m['far']:.3f} t*={pick_m['best_t']:.3f} "
                f"| raw={raw_m['csi']:.4f} ema={ema_m['csi']:.4f}) ({vsec:.1f}s)"
            )

            if pick_m["csi"] > best_csi:
                best_csi = pick_m["csi"]
                best_t = pick_m["best_t"]
                best_meta = {"best_epoch": epoch, "source": tag, **pick_m}
                best_snap = snapshot_trainable(model)
                no_improve = 0
                print(f"  * new best Tier {tau_k:.1f} mm: CSI={best_csi:.4f} (t*={best_t:.3f}, {tag})")
            else:
                no_improve += 1

            # Always restore raw weights for continued SGD training
            if use_ema:
                ema.restore(model)

            if patience > 0 and no_improve >= patience:
                print(f"  ! early stopping Tier {tau_k:.1f} mm at ep {epoch} (best CSI={best_csi:.4f})")
                hist.append(entry)
                break

        hist.append(entry)
        scheduler.step()

    if best_snap is not None:
        load_snapshot(model, best_snap)
    with torch.no_grad():
        model.cascade_cal_thresholds[tier_idx] = float(best_t)
    print(f"==> LOCKED Tier {tau_k:.1f} mm: best val CSI={best_csi:.4f}, calibrated t*={best_t:.3f}")
    return {"tier": tau_k, "best": best_meta, "history": hist}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--packed", action="store_true")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--evo-ckpt", required=True)
    ap.add_argument("--resume-from", default=None, help="optional best.pt from an earlier cascade run")
    ap.add_argument("--start-tier", type=int, default=0, help="tier index (0..5) to resume training from")
    ap.add_argument("--no-nwp", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--val-batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--patch-size", type=int, default=128)
    ap.add_argument("--epochs-tier0", type=int, default=30)
    ap.add_argument("--epochs-tier", type=int, default=24)
    ap.add_argument("--epochs-tier5", type=int, default=16)
    ap.add_argument("--lr-tier0", type=float, default=2e-4)
    ap.add_argument("--lr-tier", type=float, default=5e-4)
    ap.add_argument("--lr-tier5", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--wd-tier0", type=float, default=5e-4)
    ap.add_argument("--wd-tier", type=float, default=2e-3)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--cascade-hidden", type=int, default=48)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--patience0", type=int, default=6)
    ap.add_argument("--patience", type=int, default=5)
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
    print(f"Cascaded HTFM dataset: train={len(train_ds)} val={len(val_ds)} mode={mode} device={device}")

    mkwargs = {
        "evo_ckpt": args.evo_ckpt,
        "freeze_evo": True,
        "use_cascade_head": True,
        "cascade_hidden": args.cascade_hidden,
    }
    model = NowcastNetHTFMModel(
        in_radar_c=len(train_ds.radar_vars),
        in_nwp_c=len(train_ds.nwp_vars),
        in_len=11,
        out_len=10,
        ngf=32,
        evo_base_c=32,
        **mkwargs,
    ).to(device)
    model.nwp_time_len = train_ds.nwp_frames

    run_ts = time.strftime("%Y%m%d%H%M%S", time.localtime())
    out_dir = Path(args.out_dir) / f"nowcastnet_htfm_{run_ts}"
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
        "cascade_trainer": vars(args),
    }
    (out_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    tier_reports: list[dict] = []
    if args.resume_from:
        ckpt_p = Path(args.resume_from)
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(sd, strict=True)
        prev_hist = ckpt_p.parent / "history.json"
        if prev_hist.is_file():
            old = json.loads(prev_hist.read_text(encoding="utf-8"))
            tier_reports = old[: args.start_tier]
        print(
            f"Resumed from {ckpt_p} at start_tier={args.start_tier} "
            f"(locked cal_thresholds={[round(float(x), 4) for x in model.cascade_cal_thresholds[:args.start_tier].tolist()]})"
        )

    for k in range(args.start_tier, len(CASCADE_THRESHOLDS)):
        if k == 0:
            ep, lr, wd, pat = args.epochs_tier0, args.lr_tier0, args.wd_tier0, args.patience0
        elif k == len(CASCADE_THRESHOLDS) - 1:
            ep, lr, wd, pat = args.epochs_tier5, args.lr_tier5, args.wd_tier, max(4, args.patience - 1)
        else:
            ep, lr, wd, pat = args.epochs_tier, args.lr_tier, args.wd_tier, args.patience

        rep = train_one_tier(
            tier_idx=k,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            mode=mode,
            epochs=ep,
            lr=lr,
            min_lr=args.min_lr,
            weight_decay=wd,
            ema_decay=args.ema_decay,
            val_every=args.val_every,
            patience=pat,
        )
        tier_reports.append(rep)
        torch.save(model.state_dict(), out_dir / "best.pt")
        (out_dir / "history.json").write_text(json.dumps(tier_reports, indent=2), encoding="utf-8")

    # Final full-grid validation verification of reconstructed continuous mm output
    val_full = evaluate_all_tiers_val(model, val_loader, device, mode)
    print("\n================ Final Val Full-Grid (301x301) Reconstructed MM ================")
    print("  cal_thresholds:", [round(float(x), 3) for x in model.cascade_cal_thresholds.tolist()])
    print(f"  csi_mean (0.1-4.0) = {val_full['csi_mean']:.4f}")
    for thr in CASCADE_THRESHOLDS:
        print(
            f"  {thr:4.1f} mm: POD={val_full[f'pod_{thr:.1f}']:.3f}  "
            f"CSI={val_full[f'csi_{thr:.1f}']:.3f}  BIAS={val_full[f'bias_{thr:.1f}']:.3f}"
        )

    best_meta = {
        "cal_thresholds": [float(x) for x in model.cascade_cal_thresholds.tolist()],
        "val_reconstructed": val_full,
        "tiers": [{"tier": r["tier"], "best": r["best"]} for r in tier_reports],
    }
    (out_dir / "best_meta.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "best.pt")
    torch.save(model.state_dict(), out_dir / "last.pt")
    print(f"artifacts written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
