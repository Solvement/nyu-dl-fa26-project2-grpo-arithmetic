#!/usr/bin/env bash
# ==============================================================================
# check_jobs.sh — Inspect Slurm queue, recent sacct GPU usage, and latest logs
# ==============================================================================
set -euo pipefail

NETID="${NETID:-${USER:-unknown}}"
SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${NETID}}}"
LOG_DIR="${LOG_DIR:-${SCRATCH_DIR}/logs}"
ACCOUNT="${ACCOUNT:-}"
DAYS=7
LINES=40
JOB_ID=""
FOLLOW=0

usage() {
  cat <<'EOF'
Usage: check_jobs.sh [options]

Inspect active Slurm jobs (`squeue -u $USER`), recent `sacct` usage, and the
latest Slurm `.out` / `.err` logs under /scratch/<netid>/logs.

Options:
  --user NETID      Slurm username (default: current $USER)
  --account ACCT    Account label to display (default: not set)
  --log-dir DIR     Directory with Slurm logs (default: /scratch/<netid>/logs)
  --days N          Lookback days for sacct (default: 7)
  --lines N         Number of lines to tail from latest logs (default: 40)
  --job-id ID       Inspect logs specifically for Slurm job ID
  --follow          Follow (tail -f) the matching/latest .out log
  -h, --help        Show this help message

Examples:
  ./check_jobs.sh
  ./check_jobs.sh --days 14 --lines 80
  ./check_jobs.sh --job-id 123456 --follow
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --user)
      NETID="$2"
      SCRATCH_DIR="/scratch/${NETID}"
      LOG_DIR="${SCRATCH_DIR}/logs"
      shift 2
      ;;
    --account)
      ACCOUNT="$2"
      shift 2
      ;;
    --log-dir)
      LOG_DIR="$2"
      shift 2
      ;;
    --days)
      DAYS="$2"
      shift 2
      ;;
    --lines)
      LINES="$2"
      shift 2
      ;;
    --job-id)
      JOB_ID="$2"
      shift 2
      ;;
    --follow)
      FOLLOW=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

echo "=== 1. Active Slurm Queue (squeue -u ${NETID}) ==="
if command -v squeue >/dev/null 2>&1; then
  squeue -u "${NETID}" -o "%.10i %.16P %.18j %.8T %.10M %.10l %.5D %.16b %R" || squeue -u "${NETID}"
else
  echo "squeue not available in current environment."
fi

echo ""
echo "=== 2. Recent Job Accounting (sacct, last ${DAYS} days | account: ${ACCOUNT}) ==="
if command -v sacct >/dev/null 2>&1; then
  START_DATE="$(date -d "${DAYS} days ago" '+%Y-%m-%d' 2>/dev/null || date '+%Y-%m-%d')"
  if [[ -n "${ACCOUNT}" ]]; then
    sacct -u "${NETID}" -A "${ACCOUNT}" -S "${START_DATE}" -X \
      --format="JobID%14,JobName%20,Partition%16,Account%18,State%12,Elapsed%12,AllocTRES%28" \
      || sacct -u "${NETID}" -A "${ACCOUNT}" -S "${START_DATE}"
  else
    sacct -u "${NETID}" -S "${START_DATE}" -X \
      --format="JobID%14,JobName%20,Partition%16,Account%18,State%12,Elapsed%12,AllocTRES%28" \
      || sacct -u "${NETID}" -S "${START_DATE}"
  fi
else
  echo "sacct not available in current environment."
fi

echo ""
echo "=== 3. Slurm Output Logs (${LOG_DIR}) ==="
if [[ ! -d "${LOG_DIR}" ]]; then
  echo "Log directory does not exist yet: ${LOG_DIR}"
  exit 0
fi

if [[ -n "${JOB_ID}" ]]; then
  mapfile -t OUT_FILES < <(ls -1t "${LOG_DIR}"/*-"${JOB_ID}".out 2>/dev/null || true)
  mapfile -t ERR_FILES < <(ls -1t "${LOG_DIR}"/*-"${JOB_ID}".err 2>/dev/null || true)
else
  mapfile -t OUT_FILES < <(ls -1t "${LOG_DIR}"/*.out 2>/dev/null | head -n 3 || true)
  mapfile -t ERR_FILES < <(ls -1t "${LOG_DIR}"/*.err 2>/dev/null | head -n 3 || true)
fi

if [[ "${#OUT_FILES[@]}" -eq 0 && "${#ERR_FILES[@]}" -eq 0 ]]; then
  echo "No Slurm .out/.err logs found in ${LOG_DIR}."
  exit 0
fi

if [[ "${FOLLOW}" -eq 1 && "${#OUT_FILES[@]}" -gt 0 ]]; then
  echo "Following ${OUT_FILES[0]} (Ctrl+C to stop)..."
  exec tail -n "${LINES}" -f "${OUT_FILES[0]}"
fi

for f in "${OUT_FILES[@]}"; do
  echo ""
  echo "--- [STDOUT] ${f} (last ${LINES} lines) ---"
  tail -n "${LINES}" "${f}" || true
done

for f in "${ERR_FILES[@]}"; do
  if [[ -s "${f}" ]]; then
    echo ""
    echo "--- [STDERR] ${f} (last ${LINES} lines) ---"
    tail -n "${LINES}" "${f}" || true
  else
    echo ""
    echo "--- [STDERR] ${f} (empty) ---"
  fi
done
