#!/usr/bin/env bash
# Fresh, matched recovery of the three P0 GRPO arms. This preserves the source
# run and writes all recovery artifacts under a new repair root.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${USER:-unknown}}}"
TEMPLATE="${TEMPLATE:-${SCRIPT_DIR}/train_template.sbatch}"
SBATCH="${SBATCH:-sbatch}"
ACCOUNT="${ACCOUNT:-cs_gy_6923-2026fa}"
PARTITION="${PARTITION:-c12m85-a100-1}"
CPU_PARTITION="${CPU_PARTITION:-n2c48m24}"
VALIDATION="${VALIDATION:-${PROJECT_DIR}/validation.csv}"
CHECKPOINT_HELPER="${SCRIPT_DIR}/checkpoint_scores.py"
PYTHON="${PYTHON:-python3}"
GPU_TIME="${GPU_TIME:-06:00:00}"
CPU_TIME="${CPU_TIME:-00:20:00}"
ORIGINAL_RUN=""
REPAIR_ROOT=""
MODE=""
SEED=""
PROFILE=""
ADAPTER=""

die() { echo "ERROR: $*" >&2; exit 2; }
quote() { printf "%q" "$1"; }

usage() {
  cat <<'USAGE'
Usage:
  bash hpc/scripts/recover_p0.sh --plan ORIGINAL_RUN [--repair-root NEW_ROOT]
  bash hpc/scripts/recover_p0.sh --run ORIGINAL_RUN [--repair-root NEW_ROOT]
  bash hpc/scripts/recover_p0.sh --check-final REPAIR_ROOT ARM

The launcher creates fresh e3_grpo/e4a_format/e4b_random training outputs and
e3_val/e4a_val/e4b_val checkpoint-{50,100,150,200} validations in NEW_ROOT.
It leaves ORIGINAL_RUN unchanged. Set TEMPLATE to use another compatible
train_template.sbatch path.
USAGE
}

source_config() {
  local arm="$1"
  printf '%s/%s/config.json' "$ORIGINAL_RUN" "$arm"
}

repair_config_tag() {
  local tag
  tag="$(basename -- "$REPAIR_ROOT" | tr -cs 'A-Za-z0-9_' '_')"
  printf '%s' "${tag%_}"
}

load_source_metadata() {
  [[ -d "$ORIGINAL_RUN" ]] || die "original run directory not found: $ORIGINAL_RUN"
  [[ -f "$TEMPLATE" ]] || die "Slurm template not found: $TEMPLATE"
  [[ -f "$PROJECT_DIR/configs/e0_base.json" ]] || die "evaluation config missing: $PROJECT_DIR/configs/e0_base.json"
  [[ -f "$VALIDATION" ]] || die "validation.csv not found: $VALIDATION"
  [[ -f "$CHECKPOINT_HELPER" ]] || die "checkpoint score helper not found: $CHECKPOINT_HELPER"
  local arm cfg
  for arm in e3_grpo e4a_format e4b_random; do
    cfg="$(source_config "$arm")"
    [[ -f "$cfg" ]] || die "resolved arm config not found: $cfg"
    "$PYTHON" - "$cfg" <<'PY' || die "invalid or mismatched source config: $cfg"
import json, sys
from pathlib import Path
c = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert c.get("stage") == "grpo"
assert c.get("steps") == 200
assert c.get("use_vllm") is True
assert isinstance(c.get("seed"), int)
assert c.get("adapter") and Path(c["adapter"]).is_dir()
assert c.get("profile_path") and Path(c["profile_path"]).is_file()
PY
  done
  local source_metadata
  source_metadata=$("$PYTHON" - "$ORIGINAL_RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
configs = [json.loads((root / arm / "config.json").read_text()) for arm in
           ("e3_grpo", "e4a_format", "e4b_random")]
for key in ("seed", "adapter", "profile_path", "use_vllm", "steps", "batch_size", "grad_accum", "num_generations", "lr", "save_steps"):
    assert all(c.get(key) == configs[0].get(key) for c in configs[1:]), f"arms differ in {key}"
assert configs[0]["use_vllm"] is True and configs[0]["steps"] == 200
print("\t".join(str(configs[0][key]) for key in ("seed", "adapter", "profile_path")))
PY
  ) || die "source arms do not share a matched SFT/profile/training configuration"
  IFS=$'\t' read -r SEED ADAPTER PROFILE <<< "$source_metadata"
}

make_repair_root() {
  if [[ -z "$REPAIR_ROOT" ]]; then
    local stamp
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    REPAIR_ROOT="${ORIGINAL_RUN}-repair-${stamp}"
  fi
}

plan() {
  load_source_metadata
  make_repair_root
  [[ ! -e "$REPAIR_ROOT" ]] || die "repair root already exists: $REPAIR_ROOT"
  printf 'original_run=%s\nrepair_root=%s\nseed=%s\nadapter=%s\nprofile=%s\ntemplate=%s\n' \
    "$ORIGINAL_RUN" "$REPAIR_ROOT" "$SEED" "$ADAPTER" "$PROFILE" "$TEMPLATE"
  local arm step
  for arm in e3_grpo e4a_format e4b_random; do
    printf 'TRAIN %s: fresh 200 steps -> %s/%s\n' "$arm" "$REPAIR_ROOT" "$arm"
    for step in 50 100 150 200; do
      printf 'EVAL  %s checkpoint-%s -> %s/%s/checkpoint-%s\n' "$arm" "$step" \
        "$REPAIR_ROOT" "$(eval_name "$arm")" "$step"
    done
  done
  echo "RANK after all 12 repair validations succeed."
}

eval_name() {
  case "$1" in e3_grpo) echo e3_val;; e4a_format) echo e4a_val;; e4b_random) echo e4b_val;; esac
}

write_manifest_header() {
  printf 'stage\tjob_id\tdependency\tconfig\tadapter\tprofile\toutput\tseed\tdata\tbackend\n' > "$REPAIR_ROOT/manifest.tsv"
  "$PYTHON" - "$REPAIR_ROOT/repair_metadata.json" "$ORIGINAL_RUN" "$REPAIR_ROOT" \
    "$PROJECT_DIR" "$SEED" "$ADAPTER" "$PROFILE" "$TEMPLATE" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" <<'PY'
import json, sys
from pathlib import Path
target, original, repair, project, seed, adapter, profile, template, created = sys.argv[1:]
source_stages = ("e0_base", "e1_profile_pretrained", "e1_sft_profile", "e2_sft", "e2_sft2")
record = {
    "original_run": original,
    "repair_run": repair,
    "project_dir": project,
    "seed": int(seed),
    "adapter": adapter,
    "profile_path": profile,
    "backend": "vllm",
    "steps": 200,
    "template": template,
    "reused_read_only_source_stages": {name: str(Path(original) / name) for name in source_stages},
    "created_utc": created,
}
Path(target).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
PY
}

record_job() {
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$SEED" "$8" "$9" >> "$REPAIR_ROOT/manifest.tsv"
}

submit_gpu() {
  local stage="$1" config="$2" output="$3" adapter="$4" profile="$5" dependency="$6" data="$7" use_vllm="$8"
  local -a args=(--parsable "--account=$ACCOUNT" "--partition=$PARTITION"
    --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gres=gpu:1
    "--time=$GPU_TIME" "--output=$REPAIR_ROOT/logs/%x-%j.out"
    "--error=$REPAIR_ROOT/logs/%x-%j.err" "--job-name=$stage")
  [[ -z "$dependency" ]] || args+=("--dependency=afterok:$dependency")
  args+=("--export=ALL,PROJECT_DIR=$PROJECT_DIR,SCRATCH_DIR=$SCRATCH_DIR,CONFIG=$config,OUTPUT_DIR=$output,ADAPTER=$adapter,PROFILE_PATH=$profile,DATA=$data,USE_VLLM=$use_vllm" "$TEMPLATE")
  local id
  id="$("$SBATCH" "${args[@]}")"; id="${id%%;*}"
  [[ -n "$id" ]] || die "sbatch returned no job ID for $stage"
  local data_label backend_label
  data_label="${data:-train.csv}"
  backend_label=vllm; [[ "$use_vllm" == 1 ]] || backend_label=hf
  record_job "$stage" "$id" "$dependency" "$config" "$adapter" "$profile" "$output" "$data_label" "$backend_label"
  printf '%s\n' "$id"
}

submit_cpu() {
  local stage="$1" dependency="$2" command="$3"
  local id
  id=$("$SBATCH" --parsable "--account=$ACCOUNT" "--partition=$CPU_PARTITION" \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --gres=gpu:0 "--time=$CPU_TIME" \
    "--dependency=afterok:$dependency" "--job-name=$stage" \
    "--output=$REPAIR_ROOT/logs/%x-%j.out" "--error=$REPAIR_ROOT/logs/%x-%j.err" \
    --export=ALL "--wrap=$command")
  id="${id%%;*}"
  [[ -n "$id" ]] || die "sbatch returned no job ID for $stage"
  record_job "$stage" "$id" "$dependency" "bookkeeping" "" "" "$REPAIR_ROOT" "validation.csv" "cpu-zero-gpu"
  printf '%s\n' "$id"
}

generate_configs() {
  mkdir -p "$PROJECT_DIR/configs"
  local arm tag cfg
  tag="$(repair_config_tag)"
  for arm in e3_grpo e4a_format e4b_random; do
    cfg="$PROJECT_DIR/configs/${tag}_${arm}.json"
    [[ ! -e "$cfg" ]] || die "recovery config already exists: $cfg"
    "$PYTHON" - "$(source_config "$arm")" "$cfg" "$REPAIR_ROOT/$arm" <<'PY'
import json, sys
from pathlib import Path
source, target, output = map(Path, sys.argv[1:])
config = json.loads(source.read_text(encoding="utf-8"))
config["output_dir"] = str(output)
target.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
  done
}

check_final() {
  local root="$1" arm="$2"
  [[ "$arm" == e3_grpo || "$arm" == e4a_format || "$arm" == e4b_random ]] || die "unknown arm: $arm"
  "$PYTHON" - "$root/$arm" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
history_path, stats_path = run / "history.json", run / "stats.json"
if not history_path.is_file() or not stats_path.is_file():
    raise SystemExit(f"missing completed training history/stats under {run}")
history = json.loads(history_path.read_text(encoding="utf-8"))
steps = [int(row["step"]) for row in history if isinstance(row, dict) and "step" in row]
if not steps or steps[-1] != 200 or max(steps) != 200:
    raise SystemExit(f"expected recorded final global step 200, got {steps[-1] if steps else 'none'}")
stats = json.loads(stats_path.read_text(encoding="utf-8"))
if stats.get("stage") != "grpo":
    raise SystemExit("training stats are incomplete or invalid")
for checkpoint in (50, 100, 150, 200):
    if not (run / "trainer" / f"checkpoint-{checkpoint}").is_dir():
        raise SystemExit(f"trainer/checkpoint-{checkpoint} is missing")
print(f"verified {run}: final recorded global step 200")
PY
}

run_launch() {
  load_source_metadata
  make_repair_root
  [[ ! -e "$REPAIR_ROOT" ]] || die "repair root already exists: $REPAIR_ROOT"
  local parent_guard="$(dirname -- "$ORIGINAL_RUN")/.$(basename -- "$ORIGINAL_RUN").recovery.guard"
  ( set -o noclobber; printf '%s\n' "$REPAIR_ROOT" > "$parent_guard" ) 2>/dev/null || \
    die "recovery launch already recorded at $parent_guard"
  mkdir -p "$REPAIR_ROOT/logs"
  write_manifest_header
  generate_configs
  echo "original_run=$ORIGINAL_RUN"
  echo "repair_root=$REPAIR_ROOT"
  echo "manifest=$REPAIR_ROOT/manifest.tsv"

  local arm cfg train gate eval_id step checkpoint stage output eval_name_local
  local -a eval_ids=()
  local config_tag
  config_tag="$(repair_config_tag)"
  for arm in e3_grpo e4a_format e4b_random; do
    cfg="${config_tag}_${arm}"
    train="$(submit_gpu "${arm}_repair_train" "$cfg" "$REPAIR_ROOT/$arm" "$ADAPTER" "$PROFILE" "" "" 1)"
    gate_cmd="bash $(quote "$SCRIPT_DIR/recover_p0.sh") --check-final $(quote "$REPAIR_ROOT") $(quote "$arm")"
    gate="$(submit_cpu "${arm}_repair_final_step_gate" "$train" "$gate_cmd")"
    eval_name_local="$(eval_name "$arm")"
    for step in 50 100 150 200; do
      checkpoint="$REPAIR_ROOT/$arm/trainer/checkpoint-$step"
      output="$REPAIR_ROOT/$eval_name_local/checkpoint-$step"
      stage="${arm}_repair_val_checkpoint_${step}"
      eval_id="$(submit_gpu "$stage" e0_base "$output" "$checkpoint" "" "$gate" validation.csv 0)"
      eval_ids+=("$eval_id")
    done
  done
  local joined rank_cmd
  joined="$(IFS=:; echo "${eval_ids[*]}")"
  rank_cmd="$(quote "$PYTHON") $(quote "$CHECKPOINT_HELPER") rank --validation $(quote "$VALIDATION") --output $(quote "$REPAIR_ROOT/scored_options.json")"
  for arm in e3_grpo e4a_format e4b_random; do
    eval_name_local="$(eval_name "$arm")"
    for step in 50 100 150 200; do
      rank_cmd+=" --candidate $(quote "$arm-checkpoint-$step=$REPAIR_ROOT/$eval_name_local/checkpoint-$step")"
    done
  done
  submit_cpu recovery_rank "$joined" "$rank_cmd" >/dev/null
  echo "Queued three matched fresh 200-step arms, 12 validations, and the dependent CPU ranking job."
}

MODE="${1:---help}"
case "$MODE" in
  --plan|--run)
    shift
    ORIGINAL_RUN="${1:-}"; [[ -n "$ORIGINAL_RUN" ]] || die "original run directory required"; shift
    while (($#)); do
      case "$1" in
        --repair-root) shift; REPAIR_ROOT="${1:?--repair-root requires a path}" ;;
        --repair-root=*) REPAIR_ROOT="${1#*=}" ;;
        *) die "unknown option: $1" ;;
      esac
      shift
    done
    if [[ "$MODE" == --plan ]]; then
      plan
    else
      run_launch
    fi
    ;;
  --check-final)
    check_final "${2:?repair root required}" "${3:?arm required}"
    ;;
  -h|--help) usage ;;
  *) die "unknown mode: $MODE" ;;
esac
