#!/usr/bin/env bash
# Replay the recorded five-step vLLM smoke so its intermediate adapters survive.
#SBATCH --job-name=k-smoke-replay
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
set -euo pipefail
: "${PROJECT_DIR:?}" "${SCRATCH_DIR:?}" "${SMOKE_DIR:?}" "${REPLAY_DIR:?}" "${BUNDLE_DIR:?}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_USE_V1=0
mkdir -p "$REPLAY_DIR" "$BUNDLE_DIR"
singularity exec --nv --bind "$SCRATCH_DIR" \
  --overlay "${OVERLAY_PATH:-$SCRATCH_DIR/overlays/posttrain-env.ext3}:ro" \
  "${SIF_IMAGE:-/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif}" /bin/bash -s <<'INNER'
set -euo pipefail
source /ext3/env.sh
cd "$PROJECT_DIR"
git rev-parse HEAD > "$REPLAY_DIR/inference_commit.txt"
python - "$SMOKE_DIR" "$REPLAY_DIR" <<'PY'
import json,sys
from pathlib import Path
smoke,out=map(Path,sys.argv[1:])
cfg=json.loads((smoke/"grpo_vllm/config.json").read_text())
assert cfg["steps"] == 5 and cfg["use_vllm"] and Path(cfg["adapter"]).resolve() == (smoke/"sft/adapter").resolve()
cfg.update(output_dir=str(out/"train"),save_steps=1)
(out/"replay.json").write_text(json.dumps(cfg,indent=2))
PY
torchrun --standalone --nproc_per_node=1 -m grpo_arith --config "$REPLAY_DIR/replay.json"
python - "$SMOKE_DIR" "$REPLAY_DIR" <<'PY'
import sys,torch
from pathlib import Path
from safetensors.torch import load_file
smoke,out=map(Path,sys.argv[1:])
parent=load_file(smoke/"sft/adapter/adapter_model.safetensors")
updated=[]
for step in range(1,5):
    state=load_file(out/f"train/trainer/checkpoint-{step}/adapter_model.safetensors")
    if parent.keys() != state.keys():
        raise ValueError("Checkpoint and parent have different adapter keys")
    if any(not torch.equal(parent[k],state[k]) for k in parent):
        updated.append(str(step))
if not updated:
    raise ValueError("No intermediate checkpoint changed from SFT")
(out/"updated_steps").write_text("\n".join(updated)+"\n")
PY
while read -r step; do
  adapter="$REPLAY_DIR/train/trainer/checkpoint-$step"
  python -m grpo_arith --config configs/e0_base.json --adapter "$adapter" --output-dir "$REPLAY_DIR/val-$step"
done < "$REPLAY_DIR/updated_steps"
step=$(python - "$REPLAY_DIR" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
scores={}
for step in map(int,(out/"updated_steps").read_text().split()):
    stats=json.loads((out/f"val-{step}/stats.json").read_text())
    assert stats["predictions"] == 300
    scores[step]=stats["accuracy"]["all"]
(out/"validation_ranking.json").write_text(json.dumps(scores,indent=2))
print(min(scores,key=lambda s:(-scores[s],s)))
PY
)
adapter="$REPLAY_DIR/train/trainer/checkpoint-$step"
python -m grpo_arith --config configs/e0_base.json --data test.csv --adapter "$adapter" --output-dir "$REPLAY_DIR/test"
python -m grpo_arith.submission "$REPLAY_DIR/test" > "$REPLAY_DIR/verified.json"
python hpc/scripts/bundle_candidate.py "$REPLAY_DIR" "$REPLAY_DIR/val-$step" "$adapter" "$BUNDLE_DIR/smoke-replay-step-$step.zip"
INNER
