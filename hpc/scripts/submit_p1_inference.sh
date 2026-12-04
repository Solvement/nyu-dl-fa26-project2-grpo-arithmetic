#!/usr/bin/env bash
set -euo pipefail

SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${USER:-unknown}}}"
PROJECT_DIR="${PROJECT_DIR:-${SCRATCH_DIR}/project2-grpo-p0}"
TEMPLATE="${TEMPLATE:-${PROJECT_DIR}/hpc/scripts/train_template.sbatch}"
ACCOUNT="${ACCOUNT:-cs_gy_6923-2026fa}"
PARTITION="${PARTITION:-c12m85-a100-1}"
EXACT_TRAIN_ID="${1:?pass the exact-reward training job id}"
FORMAT_TRAIN_ID="${2:?pass the format-only training job id}"

for arm in e3 e4a; do
  if [[ "$arm" == e3 ]]; then
    dependency="$EXACT_TRAIN_ID"
  else
    dependency="$FORMAT_TRAIN_ID"
  fi
  run="runs/p1_${arm}_seed43"
  for step in 10 25 50; do
    adapter="$run/trainer/checkpoint-$step"
    for split in val test; do
      if [[ "$split" == val ]]; then
        data=validation.csv
        destination=validation
      else
        data=test.csv
        destination=test
      fi
      output="$run/$destination/step-$step"
      sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" \
        --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gres=gpu:1 \
        --time=00:20:00 --dependency="afterok:$dependency" \
        --output="$SCRATCH_DIR/logs/p1-$arm-step-$step-$split-%j.out" \
        --error="$SCRATCH_DIR/logs/p1-$arm-step-$step-$split-%j.err" \
        --export="ALL,SCRATCH_DIR=$SCRATCH_DIR,PROJECT_DIR=$PROJECT_DIR,CONFIG=e0_base,DATA=$data,ADAPTER=$adapter,OUTPUT_DIR=$output,USE_VLLM=0" \
        "$TEMPLATE"
    done
  done
done
