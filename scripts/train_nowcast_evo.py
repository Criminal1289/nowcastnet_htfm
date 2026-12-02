#!/usr/bin/env python3
"""Decoupled two-step pretraining of NowcastNet Evolution_Network (Stage 1a + 1b).

Strictly follows the advisor's decoupled training curriculum:
  * Stage 1a (Optical flow only, intensity/source-sink path truncated):
      - Trainable: ``radar_proj`` + shared encoder (``inc, down1..4``) + motion
        decoder (``up1_v..4_v, outc_v``).
      - Truncated & frozen: intensity decoder (``up1..4, outc, gamma``).
      - Objective: ``BalancedExtremePrecipLoss(evo_pred, y_rain)``
                   + ``qpe_weight * BalancedExtremePrecipLoss(hist_mm, y_hist)``
                   + ``motion_reg * L_motion(motion)`` (spatial smoothness).
      - Verifies every val check that optical flow is genuinely moving
        (displacement in px/step) and beats static persistence (``motion=0``).

  * Stage 1b (Freeze flow + encoder + radar_proj, train source-sink residual):
      - Loads Stage 1a best weights.
      - Frozen (``requires_grad=False`` & forced ``.eval()``): ``radar_proj``,
        shared encoder (``inc, down1..4``), motion decoder (``up1_v..4_v, outc_v``).
      - Trainable ONLY: intensity decoder (``up1..4, outc, gamma``).
      - Restores ``+ intensity_[:, i]`` and optimizes on ``y_rain``.
      - Exports ``evo_pretrained.pt`` (``{"radar_proj", "evo_net", "meta"}``)
        which ``nowcastnet``, ``nowcastnet_nwp``, and ``nowcastnet_htfm`` can
        load and freeze in Stage 2 via
        ``--model-kwargs '{"evo_ckpt": "<path>", "freeze_evo": true}'``.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.nowcastnet_htfm.model import NowcastNetHTFMModel as EvoHostModel
from radar_nwp_bench.data import NWPAlignment, RadarNWPDataset, build_dataloader
from radar_nwp_bench.models.common import BalancedExtremePrecipLoss

VAL_THRESHOLDS = (0.1, 0.5, 1.0, 2.0, 4.0)


def motion_smoothness_loss(motion: torch.Tensor) -> torch.Tensor:
    """NowcastNet spatial smoothness regularizer ||grad v||_2^2 on (B, T, 2, H, W)."""
    dx = motion[..., :, 1:] - motion[..., :, :-1]
    dy = motion[..., 1:, :] - motion[..., :-1, :]
    return (dx.pow(2).mean() + dy.pow(2).mean()) * 0.5


def configure_stage_1a(model: EvoHostModel) -> list[nn.Parameter]:
    """Enable radar_proj + shared encoder + motion branch; freeze intensity & generative net."""
    for p in model.parameters():
        p.requires_grad_(False)
    evo = model.evo_net
    trainable_mods = [
        model.radar_proj,
        evo.inc, evo.down1, evo.down2, evo.down3, evo.down4,
        evo.up1_v, evo.up2_v, evo.up3_v, evo.up4_v, evo.outc_v,
    ]
    for m in trainable_mods:
        for p in m.parameters():
            p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def set_stage_1a_train_mode(model: EvoHostModel) -> None:
    model.eval()
    evo = model.evo_net
    for m in (
        model.radar_proj,
        evo.inc, evo.down1, evo.down2, evo.down3, evo.down4,
        evo.up1_v, evo.up2_v, evo.up3_v, evo.up4_v, evo.outc_v,
    ):
        m.train()


def configure_stage_1b(model: EvoHostModel) -> list[nn.Parameter]:
    """Freeze radar_proj + shared encoder + motion branch; train intensity branch ONLY."""
    for p in model.parameters():
        p.requires_grad_(False)
    evo = model.evo_net
    for m in (evo.up1, evo.up2, evo.up3, evo.up4, evo.outc):
        for p in m.parameters():
            p.requires_grad_(True)
    evo.gamma.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def set_stage_1b_train_mode(model: EvoHostModel) -> None:
    model.eval()
    evo = model.evo_net
    for m in (evo.up1, evo.up2, evo.up3, evo.up4, evo.outc):
        m.train()


def _accumulate_csi(
    pred_mm: torch.Tensor,
    target_mm: torch.Tensor,
    hits: dict[float, float],
    misses: dict[float, float],
    false_alarms: dict[float, float],
) -> None:
    p = pred_mm.clamp_min(0.0)
    t = target_mm.clamp_min(0.0)
    for thr in VAL_THRESHOLDS:
        pm = p >= thr
        tm = t >= thr
        hits[thr] += float((pm & tm).sum().item())
        misses[thr] += float((~pm & tm).sum().item())
        false_alarms[thr] += float((pm & ~tm).sum().item())


def _finalize_csi(
    hits: dict[float, float],
    misses: dict[float, float],
    false_alarms: dict[float, float],
) -> dict[str, float]:
    out: dict[str, float] = {}
    csis = {}
    for thr in VAL_THRESHOLDS:
        denom = hits[thr] + misses[thr] + false_alarms[thr]
        csi = hits[thr] / denom if denom > 0 else 0.0
        b_denom = hits[thr] + misses[thr]
        bias = (hits[thr] + false_alarms[thr]) / b_denom if b_denom > 0 else 0.0
        csis[thr] = csi
        out[f"csi_{thr:.1f}"] = csi
        out[f"bias_{thr:.1f}"] = bias
    out["csi_mean"] = float(np.mean([csis[t] for t in VAL_THRESHOLDS]))
    out["csi_heavy"] = float(np.mean([csis[t] for t in (0.5, 1.0, 2.0, 4.0)]))
    return out


@torch.no_grad()
def evaluate_evo(
    model: EvoHostModel,
    val_loader,
    device: torch.device,
    criterion: BalancedExtremePrecipLoss,
    use_intensity: bool,
) -> dict[str, float]:
    model.eval()
    hits = {t: 0.0 for t in VAL_THRESHOLDS}
    misses = {t: 0.0 for t in VAL_THRESHOLDS}
    fas = {t: 0.0 for t in VAL_THRESHOLDS}
    p_hits = {t: 0.0 for t in VAL_THRESHOLDS}
    p_misses = {t: 0.0 for t in VAL_THRESHOLDS}
    p_fas = {t: 0.0 for t in VAL_THRESHOLDS}
    losses: list[float] = []
    flow_mags: list[float] = []
    rain_flow_mags: list[float] = []
    flow_p95s: list[float] = []
    int_abs_vals: list[float] = []

    for batch in val_loader:
        x_r = batch["x_radar"].to(device)
        y = batch["y_rain"].to(device)
        out = model.forward_evo(x_r, use_intensity=use_intensity)
        pred_mm = out["pred_mm"]
        loss = criterion(pred_mm, y)
        losses.append(float(loss.item()))
        _accumulate_csi(pred_mm, y, hits, misses, fas)

        # Static persistence baseline using the exact same t0 radar_proj frame
        last_t0_mm = out["hist_mm"][:, -1:].expand(-1, pred_mm.shape[1], -1, -1, -1)
        _accumulate_csi(last_t0_mm, y, p_hits, p_misses, p_fas)

        # Optical flow movement diagnostics (px per 6-min step)
        m = out["motion"]  # (B, T, 2, H, W)
        mag = torch.sqrt(m[:, :, 0].pow(2) + m[:, :, 1].pow(2) + 1e-12)
        flow_mags.append(float(mag.mean().item()))
        flow_p95s.append(float(torch.quantile(mag.flatten(), 0.95).item()))
        rain_mask = y.squeeze(2) > 0.1
        if rain_mask.any():
            rain_flow_mags.append(float(mag[rain_mask].mean().item()))
        int_abs_vals.append(float(out["intensity"].abs().mean().item()))

    res = _finalize_csi(hits, misses, fas)
    pres = _finalize_csi(p_hits, p_misses, p_fas)
    res["val_loss"] = float(np.mean(losses)) if losses else float("nan")
    res["persist_csi_mean"] = pres["csi_mean"]
    res["flow_gain_csi"] = res["csi_mean"] - pres["csi_mean"]
    res["flow_mag_mean"] = float(np.mean(flow_mags)) if flow_mags else 0.0
    res["flow_mag_rain"] = float(np.mean(rain_flow_mags)) if rain_flow_mags else 0.0
    res["flow_mag_p95"] = float(np.mean(flow_p95s)) if flow_p95s else 0.0
    res["intensity_abs_mean"] = float(np.mean(int_abs_vals)) if int_abs_vals else 0.0
    res["gamma_abs_mean"] = float(model.evo_net.gamma.detach().abs().mean().item())
    return res


def save_evo_checkpoint(path: Path, model: EvoHostModel, meta: dict) -> None:
    payload = {
        "evo_net": model.evo_net.state_dict(),
        "meta": meta,
    }
    if not isinstance(model.radar_proj, nn.Identity):
        payload["radar_proj"] = model.radar_proj.state_dict()
    torch.save(payload, path)


@torch.no_grad()
def save_diagnostic_figure(
    out_png: Path,
    model_1a_ckpt: Path,
    model_1b_ckpt: Path | None,
    val_dataset: RadarNWPDataset,
    device: torch.device,
    hist_1a: list[dict],
    hist_1b: list[dict],
) -> None:
    """Render visual proof of optical flow movement (Truth vs Persist vs 1a Flow vs 1b Flow+Res)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
    except Exception as exc:
        print(f"[warn] skip diagnostic plot ({exc})")
        return

    # Pick strongest heavy-rain sample in val
    best_idx = 0
    best_score = -1.0
    for idx in range(0, len(val_dataset), max(1, len(val_dataset) // 40)):
        item = val_dataset[idx]
        s = float((item["y_rain"] >= 2.0).sum().item())
        if s > best_score:
            best_score = s
            best_idx = idx

    sample = val_dataset[best_idx]
    x_r = sample["x_radar"].unsqueeze(0).to(device)
    y = sample["y_rain"].numpy()[:, 0]  # (10, H, W)

    model = EvoHostModel(
        in_radar_c=len(val_dataset.radar_vars),
        in_nwp_c=len(val_dataset.nwp_vars),
        in_len=val_dataset.in_len,
        out_len=val_dataset.out_len,
        ngf=32,
        evo_base_c=32,
    ).to(device)
    model.load_evo_weights(str(model_1a_ckpt))
    model.eval()
    out_1a = model.forward_evo(x_r, use_intensity=False)
    pred_1a = out_1a["pred_mm"][0, :, 0].cpu().numpy()
    persist = out_1a["hist_mm"][0, -1, 0].cpu().numpy()
    motion_1a = out_1a["motion"][0].cpu().numpy()  # (10, 2, H, W)

    pred_1b = None
    if model_1b_ckpt is not None and model_1b_ckpt.is_file():
        model.load_evo_weights(str(model_1b_ckpt))
        model.eval()
        out_1b = model.forward_evo(x_r, use_intensity=True)
        pred_1b = out_1b["pred_mm"][0, :, 0].cpu().numpy()

    levels = [0.0, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    colors = ["#ffffff", "#a6f28f", "#3dba3d", "#61b8ff", "#0000ff", "#fa00fa", "#c80064", "#800000"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, ncolors=len(colors))

    lead_steps = [1, 3, 5, 7, 9]  # +12, +24, +36, +48, +60 min
    rows = 4 if pred_1b is not None else 3
    fig, axes = plt.subplots(rows, len(lead_steps), figsize=(15, 3.0 * rows), dpi=130)
    row_labels = ["Truth (y_rain)", "Persistence (v=0)", "Stage 1a Flow Only (+quiver)"]
    if pred_1b is not None:
        row_labels.append("Stage 1b Flow(frozen)+Res")

    stride = 22
    H, W = y.shape[-2:]
    yy, xx = np.mgrid[stride // 2:H:stride, stride // 2:W:stride]

    for c, t in enumerate(lead_steps):
        lead_min = (t + 1) * 6
        panels = [y[t], persist, pred_1a[t]]
        if pred_1b is not None:
            panels.append(pred_1b[t])
        for r, field in enumerate(panels):
            ax = axes[r, c]
            im = ax.imshow(field, cmap=cmap, norm=norm, origin="lower")
            if r == 2:
                # Backward warp v=(dx,dy) samples from (x+dx, y+dy), so storm moves by (-dx, -dy)
                u_move = -motion_1a[t, 0, stride // 2:H:stride, stride // 2:W:stride]
                v_move = -motion_1a[t, 1, stride // 2:H:stride, stride // 2:W:stride]
                ax.quiver(xx, yy, u_move, v_move, color="black", angles="xy", scale_units="xy", scale=0.25, width=0.004, alpha=0.8)
            if r == 0:
                ax.set_title(f"+{lead_min} min", fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(row_labels[r], fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, pad=0.015)
    cbar.set_label("Rainfall (mm / 6min)")
    fig.suptitle(f"EvoNet Decoupled Pretraining Visual Check (val sample #{best_idx})", fontsize=12, fontweight="bold")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"saved diagnostic figure -> {out_png}")


def run_stage(
    stage_name: str,
    model: EvoHostModel,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    lr: float,
    min_lr: float,
    weight_decay: float,
    alpha_csi: float,
    qpe_weight: float,
    motion_reg: float,
    val_every: int,
    patience: int,
    use_intensity: bool,
    trainable_params: list[nn.Parameter],
    set_train_fn,
    best_ckpt_path: Path,
    meta_base: dict,
) -> tuple[list[dict], dict]:
    criterion = BalancedExtremePrecipLoss(alpha_csi=alpha_csi)
    qpe_criterion = BalancedExtremePrecipLoss(alpha_csi=0.10)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=min_lr
    )

    total_n = model.num_parameters()
    train_n = sum(p.numel() for p in trainable_params)
    print(
        f"\n================ {stage_name} ================\n"
        f"  use_intensity={use_intensity}  trainable={train_n:,} / {total_n:,}  "
        f"epochs={epochs}  lr={lr:.1e}->{min_lr:.1e}  qpe_w={qpe_weight}  motion_reg={motion_reg}"
    )

    history: list[dict] = []
    best_csi = float("-inf")
    best_meta: dict = {}
    no_improve = 0

    for epoch in range(epochs):
        set_train_fn(model)
        t0 = time.time()
        loss_tot_list, loss_evo_list, loss_qpe_list, loss_mot_list = [], [], [], []
        for batch in train_loader:
            x_r = batch["x_radar"].to(device)
            y = batch["y_rain"].to(device)
            y_hist = batch.get("y_hist")
            if y_hist is not None:
                y_hist = y_hist.to(device)

            out = model.forward_evo(x_r, use_intensity=use_intensity)
            l_evo = criterion(out["pred_mm"], y)
            l_qpe = (
                qpe_criterion(out["hist_mm"], y_hist)
                if (qpe_weight > 0.0 and y_hist is not None)
                else torch.zeros((), device=device)
            )
            l_mot = (
                motion_smoothness_loss(out["motion"])
                if motion_reg > 0.0
                else torch.zeros((), device=device)
            )
            loss = l_evo + qpe_weight * l_qpe + motion_reg * l_mot

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            loss_tot_list.append(float(loss.item()))
            loss_evo_list.append(float(l_evo.item()))
            loss_qpe_list.append(float(l_qpe.item()))
            loss_mot_list.append(float(l_mot.item()))

        cur_lr = float(optimizer.param_groups[0]["lr"])
        sec = time.time() - t0
        entry: dict = {
            "epoch": epoch,
            "loss": float(np.mean(loss_tot_list)),
            "loss_evo": float(np.mean(loss_evo_list)),
            "loss_qpe": float(np.mean(loss_qpe_list)),
            "loss_motion": float(np.mean(loss_mot_list)),
            "lr": cur_lr,
            "seconds": sec,
        }
        print(
            f"[{stage_name}] ep {epoch:02d}: loss={entry['loss']:.4f} "
            f"(evo={entry['loss_evo']:.4f} qpe={entry['loss_qpe']:.4f} mot={entry['loss_motion']:.4f}) "
            f"lr={cur_lr:.2e} ({sec:.1f}s)"
        )

        should_val = val_every > 0 and ((epoch + 1) % val_every == 0 or epoch == epochs - 1)
        if should_val:
            vt0 = time.time()
            vm = evaluate_evo(model, val_loader, device, criterion, use_intensity=use_intensity)
            vsec = time.time() - vt0
            entry["val"] = vm
            print(
                f"  val ep {epoch:02d}: loss={vm['val_loss']:.4f} csi_mean={vm['csi_mean']:.4f} "
                f"(persist={vm['persist_csi_mean']:.4f}, gain={vm['flow_gain_csi']:+.4f}) "
                f"[0.1={vm['csi_0.1']:.3f} 0.5={vm['csi_0.5']:.3f} 1.0={vm['csi_1.0']:.3f} "
                f"2.0={vm['csi_2.0']:.3f} 4.0={vm['csi_4.0']:.3f}] "
                f"flow_px(all={vm['flow_mag_mean']:.2f} rain={vm['flow_mag_rain']:.2f} p95={vm['flow_mag_p95']:.2f}) "
                f"int={vm['intensity_abs_mean']:.4f} gamma={vm['gamma_abs_mean']:.4f} ({vsec:.1f}s)"
            )
            if vm["csi_mean"] > best_csi:
                best_csi = vm["csi_mean"]
                no_improve = 0
                best_meta = {**meta_base, "stage": stage_name, "best_epoch": epoch, "val": vm}
                save_evo_checkpoint(best_ckpt_path, model, best_meta)
                print(f"  * saved {best_ckpt_path.name} (ep={epoch}, csi_mean={best_csi:.4f})")
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    print(f"  ! early stopping {stage_name} at ep {epoch} (best_csi={best_csi:.4f})")
                    history.append(entry)
                    break

        history.append(entry)
        scheduler.step()

    return history, best_meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--packed", action="store_true")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--stage", default="both", choices=["both", "flow", "residual"])
    ap.add_argument("--init-flow-ckpt", default=None, help="for --stage residual, Stage 1a ckpt path")
    ap.add_argument("--epochs-flow", type=int, default=40)
    ap.add_argument("--epochs-res", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--val-batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--patch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--alpha-csi", type=float, default=0.20)
    ap.add_argument("--qpe-weight", type=float, default=0.50)
    ap.add_argument("--motion-reg", type=float, default=0.005)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(line_buffering=True)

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
        blank_nwp=True,  # Evolution_Network is strictly radar-only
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
        blank_nwp=True,
    )
    train_loader = build_dataloader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, seed=args.seed
    )
    val_loader = build_dataloader(
        val_ds, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers, seed=args.seed
    )
    print(f"EvoNet pretrain dataset: train={len(train_ds)} val={len(val_ds)} device={device}")

    model = EvoHostModel(
        in_radar_c=len(train_ds.radar_vars),
        in_nwp_c=len(train_ds.nwp_vars),
        in_len=11,
        out_len=10,
        ngf=32,
        evo_base_c=32,
    ).to(device)

    run_ts = time.strftime("%Y%m%d%H%M%S", time.localtime())
    out_dir = Path(args.out_dir) / f"nowcast_evo_{run_ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    stage1a_ckpt = out_dir / "stage1a_flow_best.pt"
    stage1b_ckpt = out_dir / "evo_pretrained.pt"
    hist_1a: list[dict] = []
    hist_1b: list[dict] = []
    meta_1a: dict = {}
    meta_1b: dict = {}

    if args.stage in ("both", "flow"):
        params_1a = configure_stage_1a(model)
        hist_1a, meta_1a = run_stage(
            stage_name="Stage1a_FlowOnly",
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs_flow,
            lr=args.lr,
            min_lr=args.min_lr,
            weight_decay=args.weight_decay,
            alpha_csi=args.alpha_csi,
            qpe_weight=args.qpe_weight,
            motion_reg=args.motion_reg,
            val_every=args.val_every,
            patience=args.patience,
            use_intensity=False,
            trainable_params=params_1a,
            set_train_fn=set_stage_1a_train_mode,
            best_ckpt_path=stage1a_ckpt,
            meta_base={"seed": args.seed, "alpha_csi": args.alpha_csi},
        )
    else:
        if not args.init_flow_ckpt:
            raise ValueError("--stage residual requires --init-flow-ckpt")
        stage1a_ckpt = Path(args.init_flow_ckpt)

    if args.stage in ("both", "residual"):
        model.load_evo_weights(str(stage1a_ckpt))
        params_1b = configure_stage_1b(model)
        hist_1b, meta_1b = run_stage(
            stage_name="Stage1b_IntensityResidual",
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs_res,
            lr=args.lr,
            min_lr=args.min_lr,
            weight_decay=args.weight_decay,
            alpha_csi=args.alpha_csi,
            qpe_weight=0.0,
            motion_reg=0.0,
            val_every=args.val_every,
            patience=args.patience,
            use_intensity=True,
            trainable_params=params_1b,
            set_train_fn=set_stage_1b_train_mode,
            best_ckpt_path=stage1b_ckpt,
            meta_base={"seed": args.seed, "alpha_csi": args.alpha_csi, "stage1a_val": meta_1a.get("val", {})},
        )

    summary = {
        "out_dir": str(out_dir),
        "stage1a_ckpt": str(stage1a_ckpt),
        "stage1b_ckpt": str(stage1b_ckpt) if stage1b_ckpt.is_file() else None,
        "stage1a_best": meta_1a,
        "stage1b_best": meta_1b,
        "history_1a": hist_1a,
        "history_1b": hist_1b,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_diagnostic_figure(
        out_png=out_dir / "evo_stage1_check.png",
        model_1a_ckpt=stage1a_ckpt,
        model_1b_ckpt=stage1b_ckpt if stage1b_ckpt.is_file() else None,
        val_dataset=val_ds,
        device=device,
        hist_1a=hist_1a,
        hist_1b=hist_1b,
    )
    print(f"\nEvoNet pretraining DONE -> {out_dir}")
    if stage1b_ckpt.is_file():
        print(f"Stage-2 EVO_CKPT ready: {stage1b_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
