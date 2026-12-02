#!/bin/bash
#SBATCH --job-name=rnb-train
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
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

MODEL="${MODEL:-nowcastnet_htfm}"
DATA_ROOT="${DATA_ROOT:-/home/zyh/zt/data/BJ_mmap}"
OUT_ROOT="${OUT_ROOT:-runs}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-4}"
PATCH_SIZE="${PATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-2e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
LOSS="${LOSS:-standard}"
ALPHA_CSI="${ALPHA_CSI:-0.5}"
LR_SCHEDULER="${LR_SCHEDULER:-none}"
MIN_LR="${MIN_LR:-1e-5}"
VAL_EVERY="${VAL_EVERY:-0}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-4}"
SELECT_METRIC="${SELECT_METRIC:-csi_mean}"
PATIENCE="${PATIENCE:-0}"
FILTER_DRY="${FILTER_DRY:-0}"
SEED="${SEED:-0}"
NO_NWP="${NO_NWP:-0}"
MODEL_KWARGS="${MODEL_KWARGS:-}"

EXTRA_ARGS=()
EVAL_EXTRA_ARGS=()
if [[ "${NO_NWP}" == "1" ]]; then
    EXTRA_ARGS+=(--no-nwp)
    EVAL_EXTRA_ARGS+=(--no-nwp)
fi
if [[ "${FILTER_DRY}" == "1" ]]; then
    EXTRA_ARGS+=(--filter-dry)
fi
if [[ -n "${MODEL_KWARGS}" ]]; then
    EXTRA_ARGS+=(--model-kwargs "${MODEL_KWARGS}")
fi

mkdir -p "${OUT_ROOT}" run_logs/slurm

echo "=========================================================="
echo " Model BJ training   $(date -Is)"
echo "   job_id       : ${SLURM_JOB_ID:-local}"
echo "   host         : $(hostname)"
echo "   model        : ${MODEL}   no_nwp: ${NO_NWP}"
echo "   data_root    : ${DATA_ROOT}"
echo "   out_root     : ${OUT_ROOT}"
echo "   epochs       : ${EPOCHS}  batch_size: ${BATCH_SIZE}  patch_size: ${PATCH_SIZE}"
echo "   lr           : ${LR} (${LR_SCHEDULER}, min=${MIN_LR})  wd: ${WEIGHT_DECAY}"
echo "   loss         : ${LOSS}  alpha_csi: ${ALPHA_CSI}  filter_dry: ${FILTER_DRY}"
echo "   val_every    : ${VAL_EVERY}  select_metric: ${SELECT_METRIC}  patience: ${PATIENCE}"
echo "   seed         : ${SEED}"
echo "=========================================================="

TRAIN_TMP="$(mktemp)"
python scripts/train.py \
    --model "${MODEL}" \
    --data-root "${DATA_ROOT}" \
    --packed \
    --out-dir "${OUT_ROOT}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --patch-size "${PATCH_SIZE}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --loss "${LOSS}" \
    --alpha-csi "${ALPHA_CSI}" \
    --lr-scheduler "${LR_SCHEDULER}" \
    --min-lr "${MIN_LR}" \
    --val-every "${VAL_EVERY}" \
    --val-batch-size "${VAL_BATCH_SIZE}" \
    --select-metric "${SELECT_METRIC}" \
    --patience "${PATIENCE}" \
    --seed "${SEED}" \
    --log-every 25 \
    "${EXTRA_ARGS[@]}" | tee "${TRAIN_TMP}"

RUN_DIR="$(grep -oE 'artifacts written to .+' "${TRAIN_TMP}" | tail -n 1 | sed 's/^artifacts written to //')"
rm -f "${TRAIN_TMP}"
if [[ -z "${RUN_DIR}" ]] || [[ ! -d "${RUN_DIR}" ]]; then
    echo "FATAL: could not resolve RUN_DIR from train.py output" >&2
    exit 1
fi

if [[ -f "${RUN_DIR}/best.pt" ]]; then
    CKPT="${RUN_DIR}/best.pt"
    CKPT_TAG="best"
    echo "Using validation-selected best checkpoint:"
    cat "${RUN_DIR}/best_meta.json" 2>/dev/null || true
    echo
else
    CKPT="${RUN_DIR}/last.pt"
    CKPT_TAG="last"
fi

echo "=========================================================="
echo " Model BJ evaluation (split=test, ckpt=${CKPT_TAG})  $(date -Is)"
echo "   run_dir    : ${RUN_DIR}"
echo "   checkpoint : ${CKPT}"
echo "=========================================================="

python scripts/evaluate.py \
    --model "${MODEL}" \
    --checkpoint "${CKPT}" \
    --data-root "${DATA_ROOT}" \
    --packed \
    --split test \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --patch-size "${PATCH_SIZE}" \
    --seed "${SEED}" \
    --out-json "${RUN_DIR}/eval_test.json" \
    "${EVAL_EXTRA_ARGS[@]}"

if [[ -n "${SLURM_JOB_ID:-}" ]] && [[ -n "${SLURM_JOB_NAME:-}" ]]; then
    cp -f "run_logs/slurm/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out" "${RUN_DIR}/train_eval.log" 2>/dev/null || true
    cp -f "run_logs/slurm/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.err" "${RUN_DIR}/train_eval.err" 2>/dev/null || true
fi

echo "DONE $(date -Is) -> ${RUN_DIR} (ckpt=${CKPT_TAG})"
