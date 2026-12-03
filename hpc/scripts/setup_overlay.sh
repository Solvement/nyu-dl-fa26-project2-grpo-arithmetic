#!/usr/bin/env bash
# Build the persistent Singularity overlay on a 0-GPU CPU OOD session.
set -euo pipefail

NETID="${NETID:-${USER:-unknown}}"
SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${NETID}}}"
PROJECT_DIR="${PROJECT_DIR:-${SCRATCH_DIR}/Project2}"
OVERLAY_DIR="${OVERLAY_DIR:-${SCRATCH_DIR}/overlays}"
OVERLAY_TEMPLATE="${OVERLAY_TEMPLATE:-overlay-25GB-500K.ext3.gz}"
OVERLAY_NAME="${OVERLAY_NAME:-posttrain-env.ext3}"
SIF_IMAGE="${SIF_IMAGE:-/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif}"
CONDA_ENV="${CONDA_ENV:-posttrain}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
MINICONDA_URL="${MINICONDA_URL:-https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh}"
INSTALL_STACK=1
FORCE_OVERLAY=0
SHELL_ONLY=0

usage() {
  cat <<'EOF'
Usage: setup_overlay.sh [options]

Create or reuse a Singularity ext3 overlay, install a pinned Python training
stack, and cache the course's fixed base model while running on a 0-GPU CPU
OOD session. Never run setup on a GPU allocation.

Options:
  --scratch-dir DIR   Scratch base (default: /scratch/$USER)
  --project-dir DIR   Repository copy (default: $SCRATCH_DIR/Project2)
  --template NAME    Overlay template (default: overlay-25GB-500K.ext3.gz)
  --overlay-name FILE Overlay filename (default: posttrain-env.ext3)
  --sif PATH          Singularity image path
  --conda-env NAME   Conda environment name (default: posttrain)
  --python VERSION   Python version (default: 3.11)
  --force            Replace an existing overlay
  --shell            Open a read-write shell after setup
  --no-stack         Extract/create overlay only; skip packages/model
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scratch-dir) SCRATCH_DIR="$2"; OVERLAY_DIR="${SCRATCH_DIR}/overlays"; shift 2 ;;
    --project-dir) PROJECT_DIR="$2"; shift 2 ;;
    --template) OVERLAY_TEMPLATE="$2"; shift 2 ;;
    --overlay-name) OVERLAY_NAME="$2"; shift 2 ;;
    --sif) SIF_IMAGE="$2"; shift 2 ;;
    --conda-env) CONDA_ENV="$2"; shift 2 ;;
    --python) PYTHON_VERSION="$2"; shift 2 ;;
    --force) FORCE_OVERLAY=1; shift ;;
    --shell) SHELL_ONLY=1; shift ;;
    --no-stack) INSTALL_STACK=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

OVERLAY_PATH="${OVERLAY_DIR}/${OVERLAY_NAME}"
TEMPLATE_PATH="/share/apps/overlay-fs-ext3/${OVERLAY_TEMPLATE}"
if [[ -n "${SLURM_JOB_PARTITION:-}" && "${SLURM_JOB_PARTITION}" != "n2c48m24" ]]; then
  echo "ERROR: Run overlay setup only on CPU partition n2c48m24." >&2
  exit 1
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; then
  echo "ERROR: CUDA_VISIBLE_DEVICES is set; use a 0-GPU CPU session." >&2
  exit 1
fi
mkdir -p "${OVERLAY_DIR}" "${SCRATCH_DIR}/data" "${SCRATCH_DIR}/logs" \
  "${SCRATCH_DIR}/.cache/huggingface" "${SCRATCH_DIR}/.cache/torch" \
  "${SCRATCH_DIR}/.cache/pip" "${SCRATCH_DIR}/tmp"

echo "Scratch: ${SCRATCH_DIR}"
echo "Project: ${PROJECT_DIR}"
echo "Overlay: ${OVERLAY_PATH}"
echo "Image:   ${SIF_IMAGE}"
if [[ ! -f "${OVERLAY_PATH}" || "${FORCE_OVERLAY}" -eq 1 ]]; then
  [[ -f "${TEMPLATE_PATH}" ]] || { echo "Overlay template missing: ${TEMPLATE_PATH}" >&2; exit 1; }
  TEMP_OVERLAY="${OVERLAY_PATH}.tmp"
  gzip -dc "${TEMPLATE_PATH}" > "${TEMP_OVERLAY}"
  mv -f "${TEMP_OVERLAY}" "${OVERLAY_PATH}"
fi
[[ -f "${SIF_IMAGE}" ]] || { echo "Singularity image missing: ${SIF_IMAGE}" >&2; exit 1; }
command -v singularity >/dev/null || { echo "singularity not found" >&2; exit 1; }

export SCRATCH_DIR PROJECT_DIR CONDA_ENV PYTHON_VERSION MINICONDA_URL INSTALL_STACK
if [[ "${SHELL_ONLY}" -eq 1 ]]; then
  exec singularity shell --overlay "${OVERLAY_PATH}:rw" "${SIF_IMAGE}"
fi

singularity exec --bind "${SCRATCH_DIR}" --overlay "${OVERLAY_PATH}:rw" "${SIF_IMAGE}" /bin/bash -s <<'EOS'
set -euo pipefail
mkdir -p /ext3 "${SCRATCH_DIR}/tmp"
export TMPDIR="${SCRATCH_DIR}/tmp"
if [[ ! -x /ext3/miniconda3/bin/conda ]]; then
  INSTALLER="${TMPDIR}/miniconda.sh"
  curl -fsSL "${MINICONDA_URL}" -o "${INSTALLER}"
  bash "${INSTALLER}" -b -p /ext3/miniconda3
  rm -f "${INSTALLER}"
fi
source /ext3/miniconda3/etc/profile.d/conda.sh
if ! conda env list | awk '{print $1}' | grep -Fxq "${CONDA_ENV}"; then
  conda create -y --override-channels -c conda-forge -n "${CONDA_ENV}" "python=${PYTHON_VERSION}" pip
fi
printf 'export PROJECT2_CONDA_ENV=%q\n' "${CONDA_ENV}" > /ext3/env.sh
cat >> /ext3/env.sh <<'ENVEOF'
#!/usr/bin/env bash
unset -f which 2>/dev/null || true
export SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${USER}}}"
export TMPDIR="${SCRATCH_DIR}/tmp"
export PIP_CACHE_DIR="${SCRATCH_DIR}/.cache/pip"
export HF_HOME="${SCRATCH_DIR}/.cache/huggingface"
export TORCH_HOME="${SCRATCH_DIR}/.cache/torch"
export TOKENIZERS_PARALLELISM=false
source /ext3/miniconda3/etc/profile.d/conda.sh
conda activate "${PROJECT2_CONDA_ENV}"
ENVEOF
chmod +x /ext3/env.sh
source /ext3/env.sh

if [[ "${INSTALL_STACK}" == "1" ]]; then
  [[ -f "${PROJECT_DIR}/requirements.txt" ]] || { echo "Missing ${PROJECT_DIR}/requirements.txt" >&2; exit 1; }
  python -m pip install --upgrade pip
  # vLLM 0.8.5's CUDA 12.4 wheel is paired with PyTorch 2.6.0. Install torch
  # first so installing vLLM preserves this exact CUDA-enabled build.
  python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
  python -m pip install -r "${PROJECT_DIR}/requirements.txt" 'torch==2.6.0' 'vllm==0.8.5' --extra-index-url https://download.pytorch.org/whl/cu124
  python -m pip check
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen2.5-0.5B-Instruct", allow_patterns=["*.json", "*.txt", "*.safetensors"])
print("Cached Qwen/Qwen2.5-0.5B-Instruct in HF_HOME")
PY
fi
echo "Python: $(python --version)"
if [[ "${INSTALL_STACK}" == "1" ]]; then
  python -m pip show torch trl vllm
fi
EOS

echo "Overlay ready: ${OVERLAY_PATH}"
echo "GPU jobs mount it read-only; the model is cached under ${SCRATCH_DIR}/.cache/huggingface."
