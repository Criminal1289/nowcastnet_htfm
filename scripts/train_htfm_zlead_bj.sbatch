#!/bin/bash
#SBATCH --job-name=htfm-zlead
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
EPOCHS="${EPOCHS:-100}"
SEED="${SEED:-0}"
MODEL_KWARGS='{"use_z_lead": true, "keep_spatial_mean": true}'

mkdir -p "${OUT_ROOT}" run_logs/slurm

echo "=========================================================="
echo " nowcast_htfm (use_z_lead + keep_spatial_mean)  $(date -Is)"
echo "   job_id       : ${SLURM_JOB_ID:-local}"
echo "   model_kwargs : ${MODEL_KWARGS}"
echo "   epochs       : ${EPOCHS}"
echo "=========================================================="

TRAIN_TMP="$(mktemp)"
python scripts/train.py \
    --model nowcastnet_htfm \
    --data-root "${DATA_ROOT}" \
    --packed \
    --out-dir "${OUT_ROOT}" \
    --epochs "${EPOCHS}" \
    --batch-size 8 \
    --num-workers 4 \
    --patch-size 128 \
    --in-len 11 \
    --out-len 10 \
    --lr 2e-4 \
    --weight-decay 5e-4 \
    --alignment forecast \
    --loss balanced \
    --alpha-csi 0.2 \
    --lr-scheduler cosine \
    --min-lr 1e-5 \
    --val-every 4 \
    --val-batch-size 4 \
    --select-metric csi_mean \
    --model-kwargs "${MODEL_KWARGS}" \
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
