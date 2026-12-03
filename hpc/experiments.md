# Experiment and GPU Budget Tracker

Set `SCRATCH` or `SCRATCH_DIR` to your own scratch path in the commands. This runbook retains the current course allocation details: Slurm account `cs_gy_6923-2026fa`, 300 GPU-hours (18,000 GPU-minutes). Confirm current availability in Slurm/OOD before submission.

## Budget summary

| Item | Value | Notes |
| --- | --- | --- |
| GPU-hour allocation | `300.00` (18,000 minutes) | Account `cs_gy_6923-2026fa` |
| Confirmed project GPU-hours | `0.6133` | Eleven completed GPU allocations through 22:07 UTC on December 3. |
| Allocation less confirmed project usage | `299.3867` | Other account activity may affect the available balance. |

GPU-hours = allocated GPUs × elapsed wall time in hours.

## Experiment log

| Run ID | Job ID | Partition | GPUs | Walltime | GPU-hours | Config / changes | Run path | Validation / notes | Next action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `smoke` | 55136 | `c12m85-a100-1` | 1 | 00:03:42 | 0.0617 | 5 SFT, 5 HF GRPO, 5 vLLM GRPO, paired greedy eval | `runs/hpc_smoke/55136` | 46/50 exact texts and 46/50 parsed answers agreed | P0 uses colocated rollouts and HF validation |
| `e0_base` | 55190 | A100 | 1 | 00:00:56 | 0.0156 | Frozen base | `e0_base` | 139/300 validation | Complete |
| `e0_starter` | 55191 | A100 | 1 | 00:05:32 | 0.0922 | Starter GRPO, 150 steps | `e0_starter` | 540,672 parameters | Complete |
| `e0_starter_val` | 55192 | A100 | 1 | 00:00:59 | 0.0164 | Starter validation | `e0_starter_val` | 138/300 | Complete |
| `e1_profile_pretrained` | — | — | — | — | — | `e1_profile`, base policy | `runs/e1_profile_pretrained` | — | — |
| `e1_sft_profile` | — | — | — | — | — | `e1_profile`, SFT adapter | `runs/e1_sft_profile` | — | — |
| `e2_sft` | 55194 | A100 | 1 | 00:02:08 | 0.0356 | One epoch | `e2_sft` | 964,608 parameters | Complete |
| `e2_sft2` | 55195 | A100 | 1 | 00:03:36 | 0.0600 | Two epochs | `e2_sft2` | 964,608 parameters | Complete |
| `e2_sft_val` | 55196 | A100 | 1 | 00:02:37 | 0.0436 | One-epoch validation | `e2_sft_val` | 297/300 | Selected |
| `e2_sft2_val` | 55197 | A100 | 1 | 00:02:29 | 0.0414 | Two-epoch validation | `e2_sft2_val` | 294/300 | Complete |
| `k-smoke-hf` | 55186 | A100 | 1 | 00:06:46 | 0.1128 | Full validation + test | `hpc-smoke-55136-hf` | 254/300 | Submitted |
| `k-smoke-vllm` | 55187 | A100 | 1 | 00:06:54 | 0.1150 | Full HF validation + test | `hpc-smoke-55136-vllm` | 258/300 | Submitted |
| `k-p0-starter` | 55219 | A100 | 1 | 00:01:09 | 0.0192 | HF test, existing full validation | `p0-starter-55191` | 138/300 | Submitted |
| `e3_grpo` | — | — | — | — | — | GRPO from SFT adapter | `runs/e3_grpo` | — | — |
| `e4a_format` | — | — | — | — | — | Format-only control | `runs/e4a_format` | — | — |
| `e4b_random` | — | — | — | — | — | Random-reward control | `runs/e4b_random` | — | — |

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
