#!/usr/bin/env bash
# Reproducible P0 submission graph. Default is a plan; `--run` submits from a CPU
# session. A persistent launch guard prevents an accidental second copy.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${USER:-unknown}}}"
RUNS_ROOT="${RUNS_ROOT:-${PROJECT_DIR}/runs}"
TEMPLATE="${TEMPLATE:-${SCRIPT_DIR}/train_template.sbatch}"
CHECKPOINT_HELPER="${SCRIPT_DIR}/checkpoint_scores.py"
ACCOUNT="${ACCOUNT:-cs_gy_6923-2026fa}"
PARTITION="${PARTITION:-c12m85-a100-1}"
CPU_PARTITION="${CPU_PARTITION:-n2c48m24}"
BACKEND="${P0_BACKEND:-hf}"
SBATCH="${SBATCH:-sbatch}"
export PROJECT_DIR SCRATCH_DIR
RUN_DIR=""
MOCK_SLURM="${MOCK_SLURM:-0}"
ALLOW_NEW_RUN=0

usage() {
  cat <<'USAGE'
Usage:
  bash hpc/scripts/submit_p0.sh [--plan | --run [--run-id ID] [--new-run]]
  bash hpc/scripts/submit_p0.sh --continue-sft RUN_DIR
  bash hpc/scripts/submit_p0.sh --rank-grpo RUN_DIR

Output convention (matches hpc/experiments.md):
  runs/p0-<UTC timestamp>-<id>/{e0_base,e0_starter,e1_profile_pretrained,
  e1_sft_profile,e2_sft,e2_sft2,e3_grpo,e4a_format,e4b_random}/
  Validation names mirror the experiment log: e0_starter_val, e2_sft_val,
  e2_sft2_val, e3_val/checkpoint-{50,100,150,200}, e4a_val/checkpoint-*,
  and e4b_val/checkpoint-*. Top-level scored_options.json retains the ranked
  options. All evaluations use validation.csv only.

P0_BACKEND=hf (default) or P0_BACKEND=vllm controls the matched E3/E4 arms.
Validation always uses e0_base's HF greedy inference config. Run the --run
command only from a CPU login/OOD session after setup and smoke checks.
USAGE
}

die() { echo "ERROR: $*" >&2; exit 2; }

quote() { printf "%q" "$1"; }

cpu_context() {
  [[ "$MOCK_SLURM" == 1 ]] && return 0
  if [[ -n "${SLURM_JOB_ID:-}" && "${SLURM_JOB_PARTITION:-}" != "$CPU_PARTITION" ]]; then
    die "P0 orchestration must run from a CPU partition ($CPU_PARTITION), not ${SLURM_JOB_PARTITION:-unknown}"
  fi
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; then
    die "P0 orchestration must start on a zero-GPU CPU node"
  fi
}

init_run() {
  [[ -f "$TEMPLATE" ]] || die "Slurm template not found: $TEMPLATE"
  [[ -f "$PROJECT_DIR/validation.csv" ]] || die "validation.csv not found under $PROJECT_DIR"
  [[ "$BACKEND" == hf || "$BACKEND" == vllm ]] || die "P0_BACKEND must be hf or vllm"
  if [[ "$BACKEND" == vllm && "$MOCK_SLURM" != 1 && "$(uname -s)" != Linux ]]; then
    die "P0_BACKEND=vllm is supported only on Linux"
  fi
  if [[ -z "$RUN_DIR" ]]; then
    local stamp suffix
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    suffix="${RUN_ID:-${RANDOM}${RANDOM}}"
    RUN_DIR="$RUNS_ROOT/p0-${stamp}-${suffix}"
  fi
  mkdir -p "$RUNS_ROOT" "$RUN_DIR/logs"
  [[ ! -e "$RUN_DIR/manifest.tsv" ]] || die "run manifest already exists: $RUN_DIR/manifest.tsv"
  printf 'stage\tjob_id\tdependency\tconfig\tadapter\tprofile\toutput\tseed\tdata\tbackend\n' > "$RUN_DIR/manifest.tsv"
  cat > "$RUN_DIR/run.env" <<EOF
RUN_DIR=$RUN_DIR
PROJECT_DIR=$PROJECT_DIR
SCRATCH_DIR=$SCRATCH_DIR
ACCOUNT=$ACCOUNT
PARTITION=$PARTITION
CPU_PARTITION=$CPU_PARTITION
P0_BACKEND=$BACKEND
SEED=42
TRAIN_DATA=train.csv
VALIDATION_DATA=validation.csv
EOF
}

record_job() {
  local stage="$1" job_id="$2" dependency="$3" config="$4" adapter="$5" profile="$6" output="$7" seed="$8" data="$9" backend="${10}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$stage" "$job_id" "$dependency" "$config" "$adapter" "$profile" "$output" "$seed" "$data" "$backend" >> "$RUN_DIR/manifest.tsv"
}

submit_template() {
  local stage="$1" config="$2" output="$3" adapter="$4" profile="$5" dependency="$6" backend="$7"
  local -a args=(--parsable "--account=$ACCOUNT" "--partition=$PARTITION"
    --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gres=gpu:1
    "--output=$RUN_DIR/logs/%x-%j.out" "--error=$RUN_DIR/logs/%x-%j.err"
    "--job-name=$stage")
  [[ -z "$dependency" ]] || args+=("--dependency=afterok:$dependency")
  case "$stage" in e3_grpo|e4a_format|e4b_random) args+=(--time=06:00:00);; esac
  local exports="ALL,CONFIG=$config,OUTPUT_DIR=$RUN_DIR/$output,DATA=,ADAPTER=$adapter,PROFILE_PATH=$profile,USE_VLLM=$backend"
  args+=("--export=$exports" "$TEMPLATE")
  local job_id
  job_id="$("$SBATCH" "${args[@]}")"
  job_id="${job_id%%;*}"
  [[ -n "$job_id" ]] || die "sbatch returned no job ID for $stage"
  local input_data=validation.csv backend_label=hf
  case "$config" in e0_base) input_data=validation.csv;; *) input_data=train.csv;; esac
  [[ "$backend" != 1 ]] || backend_label=vllm
  [[ "$backend" != 0 ]] || backend_label=hf
  record_job "$stage" "$job_id" "$dependency" "$config" "$adapter" "$profile" "$RUN_DIR/$output" 42 "$input_data" "$backend_label"
  printf '%s\n' "$job_id"
}

submit_cpu_gate() {
  local stage="$1" dependency="$2" command="$3"
  local job_id
  job_id="$("$SBATCH" --parsable "--account=$ACCOUNT" "--partition=$CPU_PARTITION" \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --gres=gpu:0 \
    "--dependency=afterok:$dependency" "--job-name=$stage" \
    "--output=$RUN_DIR/logs/%x-%j.out" "--error=$RUN_DIR/logs/%x-%j.err" \
    --export=ALL "--wrap=$command")"
  job_id="${job_id%%;*}"
  [[ -n "$job_id" ]] || die "sbatch returned no job ID for $stage"
  record_job "$stage" "$job_id" "$dependency" "bookkeeping" "" "" "$RUN_DIR" 42 "validation.csv" "cpu-zero-gpu"
  printf '%s\n' "$job_id"
}

launch() {
  cpu_context
  [[ "${1:-}" == "--run" ]] || { usage; return 0; }
  shift
  while (($#)); do
    case "$1" in
      --run-id) shift; RUN_ID="${1:?--run-id requires an ID}" ;;
      --new-run) ALLOW_NEW_RUN=1 ;;
      *) die "unknown --run option: $1" ;;
    esac
    shift
  done
  local guard="$RUNS_ROOT/.p0-launch.guard"
  if [[ -e "$guard" ]]; then
    [[ "$ALLOW_NEW_RUN" == 1 ]] || die "previous P0 launch guard exists at $guard; inspect its manifest, then pass --new-run for an intentional repeat"
    rm -f -- "$guard"
  fi
  init_run
  ( set -o noclobber; printf '%s\n' "$RUN_DIR" > "$guard" ) 2>/dev/null || die "another P0 launch is already recorded"
  printf '%s\n' "run_dir=$RUN_DIR" "backend=$BACKEND" "manifest=$RUN_DIR/manifest.tsv"

  local e0base starter e0val e1base sft1 sft2 val1 val2 eval_gate
  e0base="$(submit_template e0_base e0_base e0_base "" "" "" "")"
  starter="$(submit_template e0_starter e0_starter e0_starter "" "" "" "")"
  e0val="$(submit_template e0_starter_val e0_base e0_starter_val "$RUN_DIR/e0_starter/adapter" "" "$starter" "")"
  e1base="$(submit_template e1_profile_pretrained e1_profile e1_profile_pretrained "" "$RUN_DIR/e1_profile_pretrained/profile.json" "" "")"
  sft1="$(submit_template e2_sft e2_sft e2_sft "" "" "" "")"
  sft2="$(submit_template e2_sft2 e2_sft2 e2_sft2 "" "" "" "")"
  val1="$(submit_template e2_sft_val e0_base e2_sft_val "$RUN_DIR/e2_sft/adapter" "" "$sft1" "")"
  val2="$(submit_template e2_sft2_val e0_base e2_sft2_val "$RUN_DIR/e2_sft2/adapter" "" "$sft2" "")"
  eval_gate="P0_BACKEND=$(quote "$BACKEND") PROJECT_DIR=$(quote "$PROJECT_DIR") SCRATCH_DIR=$(quote "$SCRATCH_DIR") RUNS_ROOT=$(quote "$RUNS_ROOT") bash $(quote "$SCRIPT_DIR/submit_p0.sh") --continue-sft $(quote "$RUN_DIR")"
  submit_cpu_gate p0-select-sft "$val1:$val2" "$eval_gate" >/dev/null
  echo "Submitted E0/E1/E2 jobs and CPU SFT selection gate. See $RUN_DIR/manifest.tsv."
  : "$e0base" "$e0val" "$e1base"
}

continue_sft() {
  cpu_context
  RUN_DIR="${1:?run directory required}"
  [[ -f "$RUN_DIR/manifest.tsv" ]] || die "run manifest missing: $RUN_DIR"
  local selected adapter profile_job e3 e4a e4b backend
  selected="$(python3 "$CHECKPOINT_HELPER" select-sft --one "$RUN_DIR/e2_sft_val" \
    --two "$RUN_DIR/e2_sft2_val" --validation "$PROJECT_DIR/validation.csv" \
    --output "$RUN_DIR/sft_selection.json")"
  adapter="$RUN_DIR/$selected/adapter"
  backend=0
  [[ "$BACKEND" == vllm ]] && backend=1
  profile_job="$(submit_template e1_sft_profile e1_profile e1_sft_profile "$adapter" \
    "$RUN_DIR/e1_sft_profile/profile.json" "" "")"
  e3="$(submit_template e3_grpo e3_grpo e3_grpo "$adapter" \
    "$RUN_DIR/e1_sft_profile/profile.json" "$profile_job" "$backend")"
  e4a="$(submit_template e4a_format e4a_format e4a_format "$adapter" \
    "$RUN_DIR/e1_sft_profile/profile.json" "$profile_job" "$backend")"
  e4b="$(submit_template e4b_random e4b_random e4b_random "$adapter" \
    "$RUN_DIR/e1_sft_profile/profile.json" "$profile_job" "$backend")"
  local steps=(50 100 150 200) id eval_ids=() arm step checkpoint stage output
  for arm in e3_grpo e4a_format e4b_random; do
    case "$arm" in e3_grpo) id="$e3";; e4a_format) id="$e4a";; e4b_random) id="$e4b";; esac
    for step in "${steps[@]}"; do
      checkpoint="$RUN_DIR/$arm/trainer/checkpoint-$step"
      stage="${arm}_val_checkpoint_${step}"
      case "$arm" in e3_grpo) output="e3_val/checkpoint-$step";; e4a_format) output="e4a_val/checkpoint-$step";; e4b_random) output="e4b_val/checkpoint-$step";; esac
      eval_ids+=("$(submit_template "$stage" e0_base "$output" "$checkpoint" "" "$id" "")")
    done
  done
  local joined; joined="$(IFS=:; echo "${eval_ids[*]}")"
  local rank_command
  rank_command="$(quote bash) $(quote "$SCRIPT_DIR/submit_p0.sh") --rank-grpo $(quote "$RUN_DIR")"
  submit_cpu_gate p0-rank-grpo "$joined" "$rank_command" >/dev/null
  echo "Selected $selected (see $RUN_DIR/sft_selection.json); queued E1/E3/E4 and validation checkpoints."
}

rank_grpo() {
  cpu_context
  RUN_DIR="${1:?run directory required}"
  local -a args=(rank --validation "$PROJECT_DIR/validation.csv" --output "$RUN_DIR/scored_options.json")
  local arm step
  for arm in e3_grpo e4a_format e4b_random; do
    for step in 50 100 150 200; do
      local eval_name
      case "$arm" in e3_grpo) eval_name=e3_val;; e4a_format) eval_name=e4a_val;; e4b_random) eval_name=e4b_val;; esac
      args+=(--candidate "$arm-checkpoint-$step=$RUN_DIR/$eval_name/checkpoint-$step")
    done
  done
  python3 "$CHECKPOINT_HELPER" "${args[@]}"
}

mode="${1:---plan}"
case "$mode" in
  --plan) usage ;;
  --run) launch "$@" ;;
  --continue-sft) shift; continue_sft "${1:-}" ;;
  --rank-grpo) shift; rank_grpo "${1:-}" ;;
  -h|--help) usage ;;
  *) die "unknown mode: $mode" ;;
esac
