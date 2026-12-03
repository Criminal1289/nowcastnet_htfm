#!/bin/bash
#SBATCH --job-name=htfm-gan463v2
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
EPOCHS="${EPOCHS:-40}"
SEED="${SEED:-0}"

mkdir -p "${OUT_ROOT}" run_logs/slurm

echo "=========================================================="
echo " End-to-End GAN+EMA HTFM (463-v2: 8mm Tail Fix + GN + K=4)  $(date -Is)"
echo "   job_id   : ${SLURM_JOB_ID:-local}"
echo "   epochs   : ${EPOCHS}"
echo "=========================================================="

TRAIN_TMP="$(mktemp)"
python scripts/train_htfm_gan.py \
    --data-root "${DATA_ROOT}" \
    --packed \
    --out-dir "${OUT_ROOT}" \
    --use-z-lead \
    --projector-weight-decay 1e-2 \
    --loss-type balanced \
    --alpha-csi 0.20 \
    --tail-csi-weight 0.08 \
    --tail-reg-weight 0.08 \
    --adv-weight 0.003 \
    --adv-weight-min 0.001 \
    --select-include-8mm \
    --dense-val-until 40 \
    --epochs "${EPOCHS}" \
    --seed "${SEED}" | tee "${TRAIN_TMP}"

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
    --out-json "${RUN_DIR}/eval_test.json"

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
    --out-json "${RUN_DIR}/eval_test_301.json"

echo "DONE $(date -Is) -> ${RUN_DIR}"
