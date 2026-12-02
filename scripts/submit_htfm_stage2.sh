#!/bin/bash
set -euo pipefail
cd /home/zyh/zt/radarNWP_NewTask

EVO_CKPT="${1:-runs/nowcast_evo_20261128141000/evo_pretrained.pt}"
if [[ ! -f "${EVO_CKPT}" ]]; then
    echo "FATAL: EVO_CKPT not found: ${EVO_CKPT}" >&2
    exit 1
fi

export MODEL="nowcastnet_htfm"
export DATA_ROOT="/home/zyh/zt/data/BJ_mmap"
export OUT_ROOT="runs"
export EPOCHS=100
export BATCH_SIZE=8
export PATCH_SIZE=128
export NUM_WORKERS=4
export LR=2e-4
export WEIGHT_DECAY=5e-4
export LOSS=balanced
export ALPHA_CSI=0.20
export LR_SCHEDULER=cosine
export MIN_LR=1e-5
export VAL_EVERY=2
export VAL_BATCH_SIZE=4
export SELECT_METRIC=csi_mean
export PATIENCE=0
export SEED=0
export MODEL_KWARGS="{\"evo_ckpt\": \"${EVO_CKPT}\", \"freeze_evo\": true}"

echo "Submitting Stage 2 nowcastnet_htfm (Radar+NWP, frozen EvoNet)..."
NO_NWP=0 sbatch --job-name=htfm-s2-nwp scripts/train_model_bj.sbatch
sleep 4
echo "Submitting Stage 2 nowcastnet_htfm (Radar-only, frozen EvoNet)..."
NO_NWP=1 sbatch --job-name=htfm-s2-rad scripts/train_model_bj.sbatch
squeue -u zyh
