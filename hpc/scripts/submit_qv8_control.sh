#!/usr/bin/env bash
set -euo pipefail

SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${USER:-unknown}}}"
PROJECT_DIR="${PROJECT_DIR:-${SCRATCH_DIR}/project2-grpo-p0}"
TEMPLATE="${TEMPLATE:-${PROJECT_DIR}/hpc/scripts/train_template.sbatch}"
ACCOUNT="${ACCOUNT:-cs_gy_6923-2026fa}"
PARTITION="${PARTITION:-c12m85-a100-1}"
mkdir -p "${SCRATCH_DIR}/logs"
cd "${PROJECT_DIR}"

common=(--parsable --account="${ACCOUNT}" --partition="${PARTITION}" --nodes=1
  --ntasks=1 --cpus-per-task=8 --mem=48G --gres=gpu:1)

if [[ -n "${EXISTING_SFT_JOB_ID:-}" ]]; then
  sft_id="${EXISTING_SFT_JOB_ID}"
else
  sft_id="$(sbatch "${common[@]}" --time=01:00:00 \
    --output="${SCRATCH_DIR}/logs/p1-qv8-sft-%j.out" \
    --error="${SCRATCH_DIR}/logs/p1-qv8-sft-%j.err" \
    --export="ALL,SCRATCH_DIR=${SCRATCH_DIR},PROJECT_DIR=${PROJECT_DIR},CONFIG=p1_qv8_sft,USE_VLLM=0" \
    "${TEMPLATE}")"
fi

grpo_id="$(sbatch "${common[@]}" --time=01:00:00 --dependency="afterok:${sft_id}" \
  --output="${SCRATCH_DIR}/logs/p1-qv8-e3-%j.out" \
  --error="${SCRATCH_DIR}/logs/p1-qv8-e3-%j.err" \
  --export="ALL,SCRATCH_DIR=${SCRATCH_DIR},PROJECT_DIR=${PROJECT_DIR},CONFIG=p1_qv8_e3_seed43,USE_VLLM=0" \
  "${TEMPLATE}")"

sbatch "${common[@]}" --time=00:20:00 --dependency="afterok:${sft_id}" \
  --output="${SCRATCH_DIR}/logs/p1-qv8-sft-val-%j.out" \
  --error="${SCRATCH_DIR}/logs/p1-qv8-sft-val-%j.err" \
  --export="ALL,SCRATCH_DIR=${SCRATCH_DIR},PROJECT_DIR=${PROJECT_DIR},CONFIG=e0_base,DATA=validation.csv,ADAPTER=runs/p1_qv8_sft/adapter,OUTPUT_DIR=runs/p1_qv8_sft_val,USE_VLLM=0" \
  "${TEMPLATE}" >/dev/null

for step in 10 25 50; do
  for split in validation test; do
    if [[ "${split}" == validation ]]; then data=validation.csv; else data=test.csv; fi
    sbatch "${common[@]}" --time=00:20:00 --dependency="afterok:${grpo_id}" \
      --output="${SCRATCH_DIR}/logs/p1-qv8-step-${step}-${split}-%j.out" \
      --error="${SCRATCH_DIR}/logs/p1-qv8-step-${step}-${split}-%j.err" \
      --export="ALL,SCRATCH_DIR=${SCRATCH_DIR},PROJECT_DIR=${PROJECT_DIR},CONFIG=e0_base,DATA=${data},ADAPTER=runs/p1_qv8_e3_seed43/trainer/checkpoint-${step},OUTPUT_DIR=runs/p1_qv8_e3_seed43/${split}/step-${step},USE_VLLM=0" \
      "${TEMPLATE}" >/dev/null
  done
done

printf 'sft_job=%s\ngrpo_job=%s\n' "${sft_id}" "${grpo_id}" \
  | tee "${SCRATCH_DIR}/logs/p1-qv8-control-job-ids.txt"
