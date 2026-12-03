#!/usr/bin/env bash
# Config-driven GRPO arithmetic job for NYU HPC Cloud Bursting.
# Set --output/--error to a scratch logs directory when submitting, because
# Slurm opens those files before this script starts.
#
# Example:
# sbatch --output="$SCRATCH_DIR/logs/%x-%j.out" \
#   --error="$SCRATCH_DIR/logs/%x-%j.err" \
#   --export=ALL,CONFIG=e3_grpo,USE_VLLM=1 \
#   hpc/scripts/train_template.sbatch

#SBATCH --job-name=grpo-arith
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

NETID="${NETID:-${USER:-unknown}}"
SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${NETID}}}"
PROJECT_DIR="${PROJECT_DIR:-${SCRATCH_DIR}/Project2}"
OVERLAY_PATH="${OVERLAY_PATH:-${SCRATCH_DIR}/overlays/posttrain-env.ext3}"
SIF_IMAGE="${SIF_IMAGE:-/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif}"
CONFIG="${CONFIG:-e0_base}"
DATA="${DATA:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
ADAPTER="${ADAPTER:-}"
PROFILE_PATH="${PROFILE_PATH:-}"
USE_VLLM="${USE_VLLM:-}"

mkdir -p "${SCRATCH_DIR}/logs" "${SCRATCH_DIR}/.cache/huggingface" \
  "${SCRATCH_DIR}/.cache/torch" "${SCRATCH_DIR}/.cache/pip" "${SCRATCH_DIR}/tmp"

if [[ ! -f "${OVERLAY_PATH}" ]]; then
  echo "ERROR: overlay not found: ${OVERLAY_PATH}" >&2
  exit 1
fi
if [[ ! -f "${SIF_IMAGE}" ]]; then
  echo "ERROR: Singularity image not found: ${SIF_IMAGE}" >&2
  exit 1
fi
if [[ ! -d "${PROJECT_DIR}" ]]; then
  echo "ERROR: project directory not found: ${PROJECT_DIR}" >&2
  exit 1
fi

export SCRATCH_DIR PROJECT_DIR CONFIG DATA OUTPUT_DIR ADAPTER PROFILE_PATH USE_VLLM
export HF_HOME="${SCRATCH_DIR}/.cache/huggingface"
export TORCH_HOME="${SCRATCH_DIR}/.cache/torch"
export PIP_CACHE_DIR="${SCRATCH_DIR}/.cache/pip"
export TMPDIR="${SCRATCH_DIR}/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "Host          : $(hostname)"
echo "Slurm job     : ${SLURM_JOB_ID:-local} (${SLURM_JOB_NAME:-grpo-arith})"
echo "Partition     : ${SLURM_JOB_PARTITION:-local}"
echo "Scratch       : ${SCRATCH_DIR}"
echo "Project       : ${PROJECT_DIR}"
echo "Config        : ${CONFIG}"
echo "Data          : ${DATA:-config default}"
echo "Output        : ${OUTPUT_DIR:-config default}"
echo "Adapter       : ${ADAPTER:-config default}"
echo "Profile       : ${PROFILE_PATH:-config default}"
echo "vLLM override : ${USE_VLLM:-config default}"
echo "Offline mode  : enabled (model must be cached before GPU allocation)"
nvidia-smi

singularity exec --nv --bind "${SCRATCH_DIR}" --overlay "${OVERLAY_PATH}:ro" "${SIF_IMAGE}" \
  /bin/bash -s <<'EOS'
set -euo pipefail
source /ext3/env.sh
cd "${PROJECT_DIR}"

[[ -f "configs/${CONFIG}.json" ]] || { echo "Missing config: configs/${CONFIG}.json" >&2; exit 1; }

CONFIG_STAGE="$(python -c 'import sys; from grpo_arith.__main__ import load_config; print(load_config(sys.argv[1])["stage"])' "configs/${CONFIG}.json")"
if [[ -n "${DATA}" ]]; then
  [[ "${CONFIG_STAGE}" == "predict" ]] || { echo "DATA/--data is valid only for prediction configs" >&2; exit 2; }
  [[ -f "${DATA}" ]] || { echo "Missing prediction data file: ${DATA}" >&2; exit 1; }
fi
RUN_USE_VLLM="${USE_VLLM}"
if [[ -z "${RUN_USE_VLLM}" ]]; then
  RUN_USE_VLLM="$(python -c 'import sys; from grpo_arith.__main__ import load_config; print("1" if load_config(sys.argv[1]).get("use_vllm", False) else "0")' "configs/${CONFIG}.json")"
fi

CMD=(python -m grpo_arith --config "configs/${CONFIG}.json")
if [[ -n "${DATA}" ]]; then
  CMD+=(--data "${DATA}")
fi
[[ -n "${OUTPUT_DIR}" ]] && CMD+=(--output-dir "${OUTPUT_DIR}")
[[ -n "${ADAPTER}" ]] && CMD+=(--adapter "${ADAPTER}")
[[ -n "${PROFILE_PATH}" ]] && CMD+=(--profile-path "${PROFILE_PATH}")
case "${RUN_USE_VLLM}" in
  1|true|TRUE|yes|YES) CMD+=(--use-vllm) ;;
  0|false|FALSE|no|NO) CMD+=(--no-use-vllm) ;;
  *) echo "USE_VLLM or config use_vllm must be true/false" >&2; exit 2 ;;
esac

echo "Python: $(python --version 2>&1)"
python -c 'import torch, trl; print(f"torch={torch.__version__} CUDA={torch.cuda.is_available()} trl={trl.__version__}")'
if [[ "${RUN_USE_VLLM}" =~ ^(1|true|TRUE|yes|YES)$ ]]; then
  # TRL 0.18.1 synchronizes adapter weights through the v0 engine's driver worker.
  export VLLM_USE_V1=0
  command -v torchrun >/dev/null || { echo "torchrun unavailable in overlay" >&2; exit 1; }
  LAUNCH=(torchrun --standalone --nproc_per_node=1 -m grpo_arith)
else
  LAUNCH=(python -m grpo_arith)
fi
echo "Command: ${LAUNCH[*]} ${CMD[*]:3}"
"${LAUNCH[@]}" "${CMD[@]:3}"
EOS
