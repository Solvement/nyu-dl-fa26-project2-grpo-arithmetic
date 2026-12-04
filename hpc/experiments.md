# Experiment and GPU Budget Tracker

Set `SCRATCH` or `SCRATCH_DIR` to your own scratch path in the commands. This runbook retains the current course allocation details: Slurm account `cs_gy_6923-2026fa`, 300 GPU-hours (18,000 GPU-minutes). Confirm current availability in Slurm/OOD before submission.

## Budget summary

One allocated GPU-hour is one allocated GPU multiplied by elapsed Slurm time. Stage timers and PyTorch peak allocations are reported separately. The account allocation is 300 GPU-hours; its current balance also depends on other account activity.

| Recorded project GPU-hours | GPU jobs with recorded allocation | Allocation less recorded project hours |
| ---: | ---: | ---: |
| 9.2503 | 58 | 290.7497 |

## Experiment log

Each row is a top-level Slurm allocation from the project manifests and candidate receipts. All listed GPU jobs requested one NVIDIA A100 on the c12m85-a100-1 partition. The first-pass GRPO jobs ended at 195 optimizer steps. First-pass validation failures are included in the compute total. CPU bookkeeping and jobs cancelled before a GPU was allocated contribute zero GPU-hours.

| Job | Stage | State | Slurm elapsed | GPU-hours |
| ---: | --- | --- | ---: | ---: |
| 55136 | `grpo-smoke` | COMPLETED | 00:03:42 | 0.0617 |
| 55186 | `k-smoke-hf` | COMPLETED | 00:06:46 | 0.1128 |
| 55187 | `k-smoke-vllm` | COMPLETED | 00:06:54 | 0.1150 |
| 55190 | `e0_base` | COMPLETED | 00:00:56 | 0.0156 |
| 55191 | `e0_starter` | COMPLETED | 00:05:32 | 0.0922 |
| 55192 | `e0_starter_val` | COMPLETED | 00:00:59 | 0.0164 |
| 55193 | `e1_profile_pretrained` | COMPLETED | 01:00:07 | 1.0019 |
| 55194 | `e2_sft` | COMPLETED | 00:02:08 | 0.0356 |
| 55195 | `e2_sft2` | COMPLETED | 00:03:36 | 0.0600 |
| 55196 | `e2_sft_val` | COMPLETED | 00:02:37 | 0.0436 |
| 55197 | `e2_sft2_val` | COMPLETED | 00:02:29 | 0.0414 |
| 55219 | `k-p0-starter` | COMPLETED | 00:01:09 | 0.0192 |
| 55242 | `e1_sft_profile` | COMPLETED | 00:43:43 | 0.7286 |
| 55243 | `e3_grpo` | COMPLETED | 00:46:42 | 0.7783 |
| 55244 | `e4a_format` | COMPLETED | 00:46:45 | 0.7792 |
| 55245 | `e4b_random` | COMPLETED | 00:48:19 | 0.8053 |
| 55246 | `e3_grpo_val_checkpoint_50` | COMPLETED | 00:02:28 | 0.0411 |
| 55247 | `e3_grpo_val_checkpoint_100` | COMPLETED | 00:02:30 | 0.0417 |
| 55248 | `e3_grpo_val_checkpoint_150` | COMPLETED | 00:02:33 | 0.0425 |
| 55249 | `e3_grpo_val_checkpoint_200` | FAILED | 00:00:21 | 0.0058 |
| 55251 | `e4a_format_val_checkpoint_100` | COMPLETED | 00:02:30 | 0.0417 |
| 55252 | `e4a_format_val_checkpoint_150` | COMPLETED | 00:02:29 | 0.0414 |
| 55253 | `e4a_format_val_checkpoint_200` | FAILED | 00:00:21 | 0.0058 |
| 55255 | `e4b_random_val_checkpoint_100` | COMPLETED | 00:02:36 | 0.0433 |
| 55256 | `e4b_random_val_checkpoint_150` | COMPLETED | 00:02:26 | 0.0406 |
| 55257 | `e4b_random_val_checkpoint_200` | FAILED | 00:00:26 | 0.0072 |
| 55272 | `k-e3_grpo-50` | COMPLETED | 00:04:18 | 0.0717 |
| 55273 | `k-e3_grpo-100` | COMPLETED | 00:04:09 | 0.0692 |
| 55274 | `k-e3_grpo-150` | COMPLETED | 00:04:14 | 0.0706 |
| 55277 | `k-e4a_format-100` | COMPLETED | 00:04:13 | 0.0703 |
| 55278 | `k-e4a_format-150` | COMPLETED | 00:04:15 | 0.0708 |
| 55281 | `k-e4b_random-100` | COMPLETED | 00:04:22 | 0.0728 |
| 55282 | `k-e4b_random-150` | COMPLETED | 00:04:17 | 0.0714 |
| 55491 | `e3_grpo_repair_train` | COMPLETED | 00:47:21 | 0.7892 |
| 55493 | `e3_grpo_repair_val_checkpoint_50` | COMPLETED | 00:02:29 | 0.0414 |
| 55494 | `e3_grpo_repair_val_checkpoint_100` | COMPLETED | 00:02:33 | 0.0425 |
| 55495 | `e3_grpo_repair_val_checkpoint_150` | COMPLETED | 00:02:28 | 0.0411 |
| 55496 | `e3_grpo_repair_val_checkpoint_200` | COMPLETED | 00:02:33 | 0.0425 |
| 55497 | `e4a_format_repair_train` | COMPLETED | 00:47:12 | 0.7867 |
| 55499 | `e4a_format_repair_val_checkpoint_50` | COMPLETED | 00:02:33 | 0.0425 |
| 55500 | `e4a_format_repair_val_checkpoint_100` | COMPLETED | 00:02:33 | 0.0425 |
| 55501 | `e4a_format_repair_val_checkpoint_150` | COMPLETED | 00:02:33 | 0.0425 |
| 55502 | `e4a_format_repair_val_checkpoint_200` | COMPLETED | 00:02:31 | 0.0419 |
| 55503 | `e4b_random_repair_train` | COMPLETED | 00:48:20 | 0.8056 |
| 55505 | `e4b_random_repair_val_checkpoint_50` | COMPLETED | 00:02:29 | 0.0414 |
| 55506 | `e4b_random_repair_val_checkpoint_100` | COMPLETED | 00:02:32 | 0.0422 |
| 55507 | `e4b_random_repair_val_checkpoint_150` | COMPLETED | 00:02:30 | 0.0417 |
| 55508 | `e4b_random_repair_val_checkpoint_200` | COMPLETED | 00:02:27 | 0.0408 |
| 55511 | `m-e3_grpo-100` | COMPLETED | 00:04:13 | 0.0703 |
| 55513 | `m-e3_grpo-200` | COMPLETED | 00:04:23 | 0.0731 |
| 55514 | `m-e4a_format-50` | COMPLETED | 00:04:14 | 0.0706 |
| 55515 | `m-e4a_format-100` | COMPLETED | 00:04:14 | 0.0706 |
| 55516 | `m-e4a_format-150` | COMPLETED | 00:04:22 | 0.0728 |
| 55517 | `m-e4a_format-200` | COMPLETED | 00:04:19 | 0.0719 |
| 55518 | `m-e4b_random-50` | COMPLETED | 00:04:12 | 0.0700 |
| 55519 | `m-e4b_random-100` | COMPLETED | 00:04:21 | 0.0725 |
| 55520 | `m-e4b_random-150` | COMPLETED | 00:04:16 | 0.0711 |
| 55630 | `matched-last-three` | COMPLETED | 00:12:31 | 0.2086 |

See the [P0 validation report](../reports/p0/README.md) for model-level resource comparisons.

## P0 submissions

For Task B, run the matched smoke first and inspect its per-stage logs and `summary.json`. The P0 launcher uses full validation for SFT and GRPO checkpoint selection. Each launch gets its own run directory and Slurm job manifest.

```bash
export SCRATCH_DIR="${SCRATCH:-/scratch/$USER}"
export PROJECT_DIR="$SCRATCH_DIR/project2-grpo-p0"
cd "$PROJECT_DIR"
sbatch --output="$SCRATCH_DIR/logs/%x-%j.out" --error="$SCRATCH_DIR/logs/%x-%j.err" hpc/scripts/smoke.sbatch
# After the smoke, select the working training backend, vllm or hf.
P0_BACKEND=vllm bash hpc/scripts/submit_p0.sh --run
# Use the unique RUN_DIR printed by the launcher for Slurm accounting.
sacct -P -j "$(awk -F '\t' 'NR>1{print $2}' "$RUN_DIR/manifest.tsv" | paste -sd,)" \
  --format=JobID,JobName%96,State,Elapsed,AllocTRES%256,MaxRSS > "$RUN_DIR/sacct.txt"
python -m grpo_arith.p0_report "$RUN_DIR" "$RUN_DIR/report" --slurm "$RUN_DIR/sacct.txt"
```

The commands below reproduce individual stages with the originally planned one-epoch SFT warm start.

Run the [overlay setup](README.md) on a zero-GPU CPU node first. From that CPU session, submit the following Bash commands. Each job uses one A100 by default. Set `PARTITION=g2-standard-12` for one L4. All outputs, input adapters, and profile references below resolve under the same scratch checkout.

```bash
export SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/$USER}}"
export PROJECT_DIR="${PROJECT_DIR:-$SCRATCH_DIR/Project2}"
cd "$PROJECT_DIR"
mkdir -p "$SCRATCH_DIR/logs"
job=(sbatch --parsable --account=cs_gy_6923-2026fa --partition="${PARTITION:-c12m85-a100-1}"
     --output="$SCRATCH_DIR/logs/%x-%j.out" --error="$SCRATCH_DIR/logs/%x-%j.err")
script=hpc/scripts/train_template.sbatch

# E0: base validation and independent starter reproduction
"${job[@]}" --job-name=e0-base --export=ALL,CONFIG=e0_base "$script"
e0=$("${job[@]}" --job-name=e0-starter --export=ALL,CONFIG=e0_starter "$script")
"${job[@]}" --dependency=afterok:"$e0" --job-name=e0-val --export=ALL,CONFIG=e0_base,ADAPTER=runs/e0_starter/adapter,OUTPUT_DIR=runs/e0_starter_val "$script"

# E1: frozen-policy train pass rates, k=16
"${job[@]}" --job-name=e1-base --export=ALL,CONFIG=e1_profile "$script"

# E2: independent one-epoch and two-epoch SFT fits
sft=$("${job[@]}" --job-name=e2-sft --export=ALL,CONFIG=e2_sft "$script")
sft2=$("${job[@]}" --job-name=e2-sft2 --export=ALL,CONFIG=e2_sft2 "$script")
"${job[@]}" --dependency=afterok:"$sft" --job-name=e2-val --export=ALL,CONFIG=e0_base,ADAPTER=runs/e2_sft/adapter,OUTPUT_DIR=runs/e2_sft_val "$script"
"${job[@]}" --dependency=afterok:"$sft2" --job-name=e2-val2 --export=ALL,CONFIG=e0_base,ADAPTER=runs/e2_sft2/adapter,OUTPUT_DIR=runs/e2_sft2_val "$script"

# E1: repeat the train pass-rate profile from the common one-epoch SFT parent
profile=$("${job[@]}" --dependency=afterok:"$sft" --job-name=e1-sft --export=ALL,CONFIG=e1_profile,ADAPTER=runs/e2_sft/adapter,OUTPUT_DIR=runs/e1_sft_profile "$script")

# E3 and E4: main exact-match run and matched reward controls
main=$("${job[@]}" --dependency=afterok:"$profile" --job-name=e3 --time=06:00:00 --export=ALL,CONFIG=e3_grpo "$script")
fmt=$("${job[@]}" --dependency=afterok:"$profile" --job-name=e4a --time=06:00:00 --export=ALL,CONFIG=e4a_format "$script")
rnd=$("${job[@]}" --dependency=afterok:"$profile" --job-name=e4b --time=06:00:00 --export=ALL,CONFIG=e4b_random "$script")

# Validate each trained adapter using the same 300 questions
"${job[@]}" --dependency=afterok:"$main" --job-name=e3-val --export=ALL,CONFIG=e0_base,ADAPTER=runs/e3_grpo/adapter,OUTPUT_DIR=runs/e3_val "$script"
"${job[@]}" --dependency=afterok:"$fmt" --job-name=e4a-val --export=ALL,CONFIG=e0_base,ADAPTER=runs/e4a_format/adapter,OUTPUT_DIR=runs/e4a_val "$script"
"${job[@]}" --dependency=afterok:"$rnd" --job-name=e4b-val --export=ALL,CONFIG=e0_base,ADAPTER=runs/e4b_random/adapter,OUTPUT_DIR=runs/e4b_val "$script"
```

All three reward arms inherit the same colocated generator settings. For an HF fallback, add `USE_VLLM=0` to each arm's `--export` list and reduce the rollout batch in all three matched configs if the GPU needs more headroom. Use the validation config with `ADAPTER=runs/e3_grpo/trainer/checkpoint-50` and a distinct output directory to score intermediate checkpoints.

Use `bash hpc/scripts/check_jobs.sh --job-id JOB_ID` to inspect logs. Record elapsed Slurm time and multiply by the number of allocated GPUs to update the budget. The booked walltimes are initial limits, and actual run time depends on the hardware and generations.
