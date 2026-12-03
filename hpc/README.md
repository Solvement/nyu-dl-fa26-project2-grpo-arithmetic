# NYU HPC Cloud Bursting Runbook

This runbook keeps the project workflow reproducible without embedding a personal NetID or scratch path. Set `SCRATCH` or `SCRATCH_DIR` and `PROJECT_DIR` for your account before running commands. The examples assume the project files, including `configs/`, `grpo_arith/`, CSV data, and `requirements.txt`, are copied to the scratch project directory.

## Cluster workflow

Open [NYU Burst Open OnDemand](https://ood.burst.hpc.nyu.edu/) (NYU VPN off campus and Duo may be required). Use its Code Server or Jupyter app on the CPU-only `n2c48m24` partition with zero GPUs for file transfer, package/model setup, and editing; the standalone “Open in Terminal” app disconnects. Submit training through Slurm on a GPU partition. Burst cluster GPU partitions shut down idle allocations, so do not do lengthy setup in a GPU session. Mount the ext3 overlay read-write only during CPU setup and read-only in GPU jobs.

Useful cluster operations retained from the original runbook:

- Slurm account: `cs_gy_6923-2026fa`; allocation: 300 GPU-hours (18,000 GPU-minutes). Track consumed time in [experiments.md](experiments.md).
- CPU-only partition: `n2c48m24`; GPU options include `g2-standard-12` (one L4), `g2-standard-24` (two L4s), `c12m85-a100-1` (one A100), and `c24m170-a100-2` (two A100s). Check current OOD/Slurm availability before submitting.
- `pull_from_torch.sh` transfers data from the Torch DTN with `scp -rp`; `--dry-run` prints the command without connecting. A Duo approval is needed for an actual transfer.
- `check_jobs.sh` shows `squeue`, recent `sacct` accounting, and Slurm logs; use `--job-id ID --follow` to tail a run.
- Keep model cache, data, runs, overlays, temporary files, and Slurm logs under scratch rather than home.

## CPU setup and offline model cache

On the CPU-only OOD terminal, set your paths and prepare the project/data directories:

```bash
export NETID="${USER}"
export SCRATCH_DIR="${SCRATCH:-/scratch/${NETID}}"
export PROJECT_DIR="${SCRATCH_DIR}/Project2"
mkdir -p "${SCRATCH_DIR}"/{data,overlays,logs}
```

Copy/sync the repository into `PROJECT_DIR` and place the permitted `train.csv`, `validation.csv`, and `test.csv` at the repository root. Then build the overlay and install the pinned stack plus the fixed course model while still on CPU:

```bash
cd "${PROJECT_DIR}"
bash hpc/scripts/setup_overlay.sh --scratch-dir "${SCRATCH_DIR}" --project-dir "${PROJECT_DIR}"
```

Defaults are the 25 GB ext3 template and the CUDA 12.6 Singularity image. Package pins are the versions in the repository `requirements.txt`, plus `torch==2.6.0` from the PyTorch CUDA 12.4 wheel index and `vllm==0.8.5`. vLLM 0.8.5's upstream CUDA requirements pin torch 2.6.0, and its upstream Docker build uses CUDA 12.4; TRL's v0.18 release added colocate support. These are source-validated pins, but this repository has not run a GPU/HPC compatibility job. References: [vLLM 0.8.5 CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.8.5/requirements/cuda.txt), [vLLM 0.8.5 Dockerfile](https://github.com/vllm-project/vllm/blob/v0.8.5/docker/Dockerfile), [vLLM 0.8.5 GPU installation](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/gpu.html), [TRL v0.18.0 release](https://github.com/huggingface/trl/releases/tag/v0.18.0), [TRL v0.18.1 vLLM guide](https://github.com/huggingface/trl/blob/v0.18.1/docs/source/vllm_integration.md).

The setup downloads `Qwen/Qwen2.5-0.5B-Instruct` into the HF cache on CPU. GPU jobs set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `HF_DATASETS_OFFLINE=1`; complete the download before submitting a job. Use `--no-stack` only to create the filesystem overlay without installing packages/model.

## Stage and CLI mapping

The JSON config determines the stage. Use the same CLI interface for every stage:

```bash
python -m grpo_arith --config configs/e0_base.json
```

Optional flags are `--output-dir PATH`, `--adapter PATH`, `--profile-path PATH`, `--data PATH`, and either `--use-vllm` or `--no-use-vllm`. If omitted, a run writes to `runs/<config-stem>`; adapters and profiles default to `<run>/adapter` and `<run>/profile.json`. For E3 and E4, the configured default inputs are `runs/e2_sft/adapter` and `runs/e1_sft_profile/profile.json`.

| Config | Stage |
| --- | --- |
| `e0_base` | Frozen base validation/evaluation |
| `e0_starter` | Starter GRPO baseline |
| `e1_profile` | Difficulty/pass-rate profiling |
| `e2_sft` | SFT warm start |
| `e2_sft2` | Alternate SFT experiment |
| `e3_grpo` | GRPO after SFT |
| `e4a_format` | Format-only control |
| `e4b_random` | Random-reward control |

Profile both pretrained and SFT policies with distinct output paths; E1 should not overwrite its first result:

```bash
python -m grpo_arith --config configs/e1_profile.json \
  --output-dir runs/e1_profile_pretrained --profile-path runs/e1_profile_pretrained/profile.json
python -m grpo_arith --config configs/e1_profile.json \
  --adapter runs/e2_sft/adapter --output-dir runs/e1_sft_profile \
  --profile-path runs/e1_sft_profile/profile.json
```

## Submit a run

The Slurm template defaults to one GPU on `c12m85-a100-1`. Override the partition/resources with normal `sbatch` flags. Pass the stage using `CONFIG`, and optional CLI values as environment variables. `USE_VLLM=1` selects `torchrun --standalone --nproc_per_node=1 -m grpo_arith`; `USE_VLLM=0` selects `python -m grpo_arith`; an empty value follows the resolved config, including inherited config values. For example:

```bash
cd "${PROJECT_DIR}"
mkdir -p "${SCRATCH_DIR}/logs"
sbatch --partition=c12m85-a100-1 --gres=gpu:1 --time=04:00:00 \
  --output="${SCRATCH_DIR}/logs/%x-%j.out" \
  --error="${SCRATCH_DIR}/logs/%x-%j.err" \
  --export=ALL,CONFIG=e3_grpo,USE_VLLM=1 \
  hpc/scripts/train_template.sbatch
```

The defaults use `runs/<config-stem>`; override without changing config using exported variables:

```bash
--export=ALL,CONFIG=e4a_format,OUTPUT_DIR="${SCRATCH_DIR}/runs/e4a_format",USE_VLLM=0
```

Supported environment-to-CLI mappings are `OUTPUT_DIR` → `--output-dir`, `ADAPTER` → `--adapter`, `PROFILE_PATH` → `--profile-path`, and `USE_VLLM` → `--use-vllm`/`--no-use-vllm`. Set `DATA` only for prediction configs; training and profiling use their config/runtime training-data defaults. Set `PROJECT_DIR`, `SCRATCH_DIR` (or `SCRATCH`), and `OVERLAY_PATH` if using non-default locations. Create the log directory before `sbatch`, because Slurm opens output files before the job script begins.

## Post-run validation

The [P0 job commands](experiments.md) queue one validation job per trained adapter using Slurm dependencies. They also record comparisons in distinct directories against the supplied validation split. Run the report notebook after copying those directories back to the workstation.
