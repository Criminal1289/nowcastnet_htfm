#!/bin/bash
#SBATCH --job-name=nowcast-evo
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=run_logs/slurm/%x-%j.out
#SBATCH --error=run_logs/slurm/%x-%j.err

set -eo pipefail
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate radar_nwp
set -u

cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"

DATA_ROOT="${DATA_ROOT:-/home/zyh/zt/data/BJ_mmap}"
OUT_ROOT="${OUT_ROOT:-runs}"
EPOCHS_FLOW="${EPOCHS_FLOW:-40}"
EPOCHS_RES="${EPOCHS_RES:-40}"
BATCH_SIZE="${BATCH_SIZE:-8}"
PATCH_SIZE="${PATCH_SIZE:-128}"
LR="${LR:-2e-4}"
MIN_LR="${MIN_LR:-1e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-5e-4}"
ALPHA_CSI="${ALPHA_CSI:-0.20}"
QPE_WEIGHT="${QPE_WEIGHT:-0.50}"
MOTION_REG="${MOTION_REG:-0.005}"
VAL_EVERY="${VAL_EVERY:-2}"
PATIENCE="${PATIENCE:-10}"
SEED="${SEED:-0}"

mkdir -p "${OUT_ROOT}" run_logs/slurm

python scripts/train_nowcast_evo.py \
    --data-root "${DATA_ROOT}" \
    --packed \
    --out-dir "${OUT_ROOT}" \
    --stage both \
    --epochs-flow "${EPOCHS_FLOW}" \
    --epochs-res "${EPOCHS_RES}" \
    --batch-size "${BATCH_SIZE}" \
    --patch-size "${PATCH_SIZE}" \
    --lr "${LR}" \
    --min-lr "${MIN_LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --alpha-csi "${ALPHA_CSI}" \
    --qpe-weight "${QPE_WEIGHT}" \
    --motion-reg "${MOTION_REG}" \
    --val-every "${VAL_EVERY}" \
    --patience "${PATIENCE}" \
    --seed "${SEED}"
