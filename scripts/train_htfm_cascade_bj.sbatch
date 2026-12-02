#!/bin/bash
#SBATCH --job-name=htfm-casc
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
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
EVO_CKPT="${EVO_CKPT:-runs/nowcast_evo_20261128141000/evo_pretrained.pt}"
RESUME_FROM="${RESUME_FROM:-}"
START_TIER="${START_TIER:-0}"
NO_NWP="${NO_NWP:-0}"
SEED="${SEED:-0}"

if [[ ! -f "${EVO_CKPT}" ]]; then
    echo "FATAL: EVO_CKPT not found: ${EVO_CKPT}" >&2
    exit 1
fi

EXTRA_ARGS=()
EVAL_EXTRA_ARGS=()
if [[ "${NO_NWP}" == "1" ]]; then
    EXTRA_ARGS+=(--no-nwp)
    EVAL_EXTRA_ARGS+=(--no-nwp)
fi
if [[ -n "${RESUME_FROM}" ]]; then
    EXTRA_ARGS+=(--resume-from "${RESUME_FROM}" --start-tier "${START_TIER}")
fi

mkdir -p "${OUT_ROOT}" run_logs/slurm

echo "=========================================================="
echo " Cascaded Frozen-Tier HTFM Training  $(date -Is)"
echo "   job_id   : ${SLURM_JOB_ID:-local}  no_nwp: ${NO_NWP}"
echo "   evo_ckpt : ${EVO_CKPT}"
echo "=========================================================="

TRAIN_TMP="$(mktemp)"
python scripts/train_htfm_cascade.py \
    --data-root "${DATA_ROOT}" \
    --packed \
    --out-dir "${OUT_ROOT}" \
    --evo-ckpt "${EVO_CKPT}" \
    --seed "${SEED}" \
    "${EXTRA_ARGS[@]}" | tee "${TRAIN_TMP}"

RUN_DIR="$(grep -oE 'artifacts written to .+' "${TRAIN_TMP}" | tail -n 1 | sed 's/^artifacts written to //')"
rm -f "${TRAIN_TMP}"
if [[ -z "${RUN_DIR}" ]] || [[ ! -d "${RUN_DIR}" ]]; then
    echo "FATAL: could not resolve RUN_DIR" >&2
    exit 1
fi

echo "=========================================================="
echo " Eval split=test (128x128 stitched)  $(date -Is)"
echo "   run_dir: ${RUN_DIR}"
echo "=========================================================="
python scripts/evaluate.py \
    --model nowcastnet_htfm \
    --checkpoint "${RUN_DIR}/best.pt" \
    --data-root "${DATA_ROOT}" \
    --packed \
    --split test \
    --batch-size 8 \
    --num-workers 4 \
    --patch-size 128 \
    --seed "${SEED}" \
    --out-json "${RUN_DIR}/eval_test.json" \
    "${EVAL_EXTRA_ARGS[@]}"

echo "=========================================================="
echo " Eval split=test (301x301 full-grid)  $(date -Is)"
echo "=========================================================="
python scripts/evaluate.py \
    --model nowcastnet_htfm \
    --checkpoint "${RUN_DIR}/best.pt" \
    --data-root "${DATA_ROOT}" \
    --packed \
    --split test \
    --batch-size 4 \
    --num-workers 4 \
    --patch-size 301 \
    --seed "${SEED}" \
    --out-json "${RUN_DIR}/eval_test_301.json" \
    "${EVAL_EXTRA_ARGS[@]}"

echo "DONE $(date -Is) -> ${RUN_DIR}"
