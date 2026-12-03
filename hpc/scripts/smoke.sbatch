#!/usr/bin/env bash
# One-allocation HPC smoke: 5-step SFT, HF/vLLM GRPO, then paired inference.
# Before submission, create the log directory and use:
# sbatch --output="$SCRATCH_DIR/logs/%x-%j.out" \
#   --error="$SCRATCH_DIR/logs/%x-%j.err" hpc/scripts/smoke.sbatch

#SBATCH --job-name=grpo-smoke
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

NETID="${NETID:-${USER:-unknown}}"
SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${NETID}}}"
PROJECT_DIR="${PROJECT_DIR:-${SCRATCH_DIR}/Project2}"
OVERLAY_PATH="${OVERLAY_PATH:-${SCRATCH_DIR}/overlays/posttrain-env.ext3}"
SIF_IMAGE="${SIF_IMAGE:-/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif}"

for path in "${OVERLAY_PATH}" "${SIF_IMAGE}"; do
  [[ -f "${path}" ]] || { echo "ERROR: required file not found: ${path}" >&2; exit 1; }
done
[[ -d "${PROJECT_DIR}" ]] || { echo "ERROR: project directory not found: ${PROJECT_DIR}" >&2; exit 1; }

export SCRATCH_DIR PROJECT_DIR
export HF_HOME="${SCRATCH_DIR}/.cache/huggingface"
export TORCH_HOME="${SCRATCH_DIR}/.cache/torch"
export PIP_CACHE_DIR="${SCRATCH_DIR}/.cache/pip"
export TMPDIR="${SCRATCH_DIR}/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "${SCRATCH_DIR}/logs" "${HF_HOME}" "${TORCH_HOME}" "${PIP_CACHE_DIR}" "${TMPDIR}"

echo "Host          : $(hostname)"
echo "Slurm job     : ${SLURM_JOB_ID:-local} (${SLURM_JOB_NAME:-grpo-smoke})"
echo "Scratch       : ${SCRATCH_DIR}"
echo "Project       : ${PROJECT_DIR}"
echo "Overlay       : ${OVERLAY_PATH} (read-only)"
echo "Offline mode  : enabled"
nvidia-smi

singularity exec --nv --bind "${SCRATCH_DIR}" --overlay "${OVERLAY_PATH}:ro" "${SIF_IMAGE}" \
  /bin/bash -s <<'EOS'
set -euo pipefail
source /ext3/env.sh
cd "${PROJECT_DIR}"
python hpc/scripts/run_smoke.py
EOS
