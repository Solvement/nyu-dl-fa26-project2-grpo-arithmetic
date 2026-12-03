#!/usr/bin/env bash
# ==============================================================================
# pull_from_torch.sh — Pull datasets/checkpoints from NYU Torch DTN to Burst
#
# Run inside a 0-GPU CPU OOD Interactive App session (n2c48m24).
# Transfers from dtn.torch.hpc.nyu.edu via `scp -rp` require Duo 2FA approval.
# ==============================================================================
set -euo pipefail

NETID="${NETID:-${USER:-unknown}}"
TORCH_USER="${TORCH_USER:-${NETID}}"
DTN_HOST="${DTN_HOST:-dtn.torch.hpc.nyu.edu}"
SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${NETID}}}"
DEST_DIR="${DEST_DIR:-${SCRATCH_DIR}/data}"
DRY_RUN=0
REMOTE_PATH=""

usage() {
  cat <<'EOF'
Usage: pull_from_torch.sh [options] <remote_path_on_torch>

Wrap `scp -rp` from dtn.torch.hpc.nyu.edu into /scratch/<netid>/data/.
Requires Duo 2FA during transfer. Run on CPU-only `n2c48m24` (0 GPUs).

Arguments:
  <remote_path_on_torch>  Source file or directory path on Torch
                          (e.g. /scratch/<netid>/datasets/sft_data)

Options:
  --src PATH              Remote source path on Torch (alternative to positional arg)
  --dest DIR              Local destination directory on Burst
                          (default: /scratch/<netid>/data)
  --user NETID            Torch SSH username (default: current $USER)
  --netid NETID           Burst NetID used for default /scratch/<netid>
  --host HOST             DTN hostname (default: dtn.torch.hpc.nyu.edu)
  --dry-run               Print the scp command without executing it
  -h, --help              Show this help message

Examples:
  ./pull_from_torch.sh /scratch/<netid>/datasets/posttrain_v1
  ./pull_from_torch.sh --src /scratch/<netid>/models/base --dest /scratch/<netid>/data/models
  ./pull_from_torch.sh --dry-run /scratch/<netid>/datasets/posttrain_v1
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src)
      REMOTE_PATH="$2"
      shift 2
      ;;
    --dest)
      DEST_DIR="$2"
      shift 2
      ;;
    --user)
      TORCH_USER="$2"
      shift 2
      ;;
    --netid)
      NETID="$2"
      TORCH_USER="${TORCH_USER:-${NETID}}"
      SCRATCH_DIR="/scratch/${NETID}"
      DEST_DIR="${SCRATCH_DIR}/data"
      shift 2
      ;;
    --host)
      DTN_HOST="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "${REMOTE_PATH}" ]]; then
        echo "ERROR: Unexpected extra positional argument: $1" >&2
        usage >&2
        exit 1
      fi
      REMOTE_PATH="$1"
      shift
      ;;
  esac
done

if [[ -z "${REMOTE_PATH}" ]]; then
  echo "ERROR: Missing <remote_path_on_torch>." >&2
  usage >&2
  exit 1
fi

# Guard against running long network transfers on an allocated GPU instance.
if [[ -n "${SLURM_JOB_PARTITION:-}" ]] && [[ "${SLURM_JOB_PARTITION}" != "n2c48m24" ]]; then
  echo "WARNING: Running on partition '${SLURM_JOB_PARTITION}'." >&2
  echo "         Run DTN transfers on CPU-only 'n2c48m24' (0 GPUs) to avoid GPU idle shutdown." >&2
fi

mkdir -p "${DEST_DIR}"

REMOTE_SPEC="${TORCH_USER}@${DTN_HOST}:${REMOTE_PATH}"
CMD=(scp -rp "${REMOTE_SPEC}" "${DEST_DIR}/")

echo "=== Torch DTN Transfer ==="
echo "Source      : ${REMOTE_SPEC}"
echo "Destination : ${DEST_DIR}/"
echo "Note        : Duo 2FA prompt/approval will be required on connection."
echo "Command     : ${CMD[*]}"
echo "=========================="

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] Skipping execution."
  exit 0
fi

"${CMD[@]}"

echo "Transfer finished at $(date '+%Y-%m-%d %H:%M:%S')."
echo "Contents of ${DEST_DIR}:"
ls -lh "${DEST_DIR}"
