#!/bin/bash
#SBATCH --job-name=nowcastnet-bj
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=run_logs/slurm/%x-%j.out
#SBATCH --error=run_logs/slurm/%x-%j.err

set -eo pipefail
export MODEL="${MODEL:-nowcastnet}"
export NO_NWP="${NO_NWP:-1}"
exec bash "${SLURM_SUBMIT_DIR}/scripts/train_model_bj.sbatch"
