#!/usr/bin/env bash
# Score one existing GRPO adapter and produce its matching test artifact.
# Export PROJECT_DIR, ADAPTER and CANDIDATE_DIR. Optionally set VALIDATION_DIR
# to a completed 300-row HF evaluation of the same adapter.
#SBATCH --job-name=arith-candidate
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00

set -euo pipefail
: "${PROJECT_DIR:?}" "${ADAPTER:?}" "${CANDIDATE_DIR:?}"
cd "$PROJECT_DIR"
export CONFIG=e0_base USE_VLLM=0 PROFILE_PATH=
mkdir -p "$CANDIDATE_DIR"
git rev-parse HEAD > "$CANDIDATE_DIR/inference_commit.txt"
if [[ -z "${VALIDATION_DIR:-}" ]]; then
  VALIDATION_DIR="$CANDIDATE_DIR/validation"
  DATA=validation.csv OUTPUT_DIR="$VALIDATION_DIR" bash hpc/scripts/train_template.sbatch
fi
[[ -s "$VALIDATION_DIR/stats.json" && -s "$VALIDATION_DIR/traces.jsonl" ]]
printf '%s\n' "$VALIDATION_DIR" > "$CANDIDATE_DIR/validation_source.txt"
DATA=test.csv OUTPUT_DIR="$CANDIDATE_DIR/test" bash hpc/scripts/train_template.sbatch
python3 -m grpo_arith.submission "$CANDIDATE_DIR/test" > "$CANDIDATE_DIR/verified.json"
if [[ -n "${BUNDLE_DIR:-}" ]]; then
  python3 hpc/scripts/bundle_candidate.py "$CANDIDATE_DIR" "$VALIDATION_DIR" "$ADAPTER" \
    "$BUNDLE_DIR/$(basename "$CANDIDATE_DIR").zip"
fi
