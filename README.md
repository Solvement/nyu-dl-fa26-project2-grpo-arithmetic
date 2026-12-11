# GRPO for arithmetic with Qwen2.5-0.5B-Instruct

This solo NYU Deep Learning project by Kaiwen Yang evaluates whether group-relative policy optimization improves greedy arithmetic accuracy over the frozen model and a supervised LoRA warm start. The original `baseline.py`, `reward.py`, and Colab notebook reproduce the supplied starter. The configurable experiments live in `grpo_arith/`. The competition deadline is December 13, 2026 at 11:59 p.m. ET.

Kaggle: team `Kevin_1220` (username `kevin1220`), competition `nyu-dl-f26-project-2`.

On the 300-question validation set, the one-epoch SFT warm start scored 297/300. The selected seed-43 exact-reward checkpoint scored 299/300, including 99/100 hard questions; it fixes two SFT errors without regressing a correct answer. [P0 validation report and training curves](reports/p0/README.md) · [Final adapter and submission](final/README.md)

## Data and evaluation protocol

Training and stochastic pass-rate profiling read the 1,800 supplied training questions. SFT generates short numeric intermediate steps for those same expressions and masks the prompt in its loss. The 300 labeled validation rows are used for checkpoint and experiment selection. The 600 unlabeled test rows are used for submission generation. Each split has equal numbers of easy, medium, and hard questions.

Inference uses one fixed chat prompt built by `reward.messages(expression)`, one greedy completion per question, and the original `reward.parse_answer`. The P0 evaluations use 128 new tokens. The parser expects one final marker on the last nonempty line. An invalid completion yields the starter sentinel. Row IDs identify results, and difficulty labels are used to aggregate scores. All submission answers come directly from parsed model completions.

| Training configuration | Placement across all 24 layers | Trainable parameters |
|---|---|---:|
| Frozen base | None | 0 |
| E0 starter | Query and value, rank 8, alpha 16 | 540,672 |
| E2–E4 | Gate, up, down at rank 2 and query, key, value, output at rank 1, alpha 32 | 964,608 |

Each training stage measures the actual trainable parameters and enforces the one-million cap. E3 continues the single adapter saved by E2. Use E2 minus base to report the SFT contribution and E3 minus its E2 parent for the incremental GRPO contribution.

## Local setup

Use Python 3.11 in a virtual environment. On Windows with an RTX 5060 Laptop GPU, the following installs the CUDA 12.8 build and the experiment dependencies. The first model or tokenizer load requires access to Hugging Face. All commands assume the repository root as the working directory.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pytest -q
```

On Linux, activate the project environment with `source .venv/bin/activate`. For the single-GPU Linux vLLM stack and CPU-node setup use the [cluster runbook](hpc/README.md). The [P0 Slurm commands](hpc/experiments.md) cover the A100 and L4 partitions.

## Reproduce the experiments

Each command loads a JSON config. An `extends` entry inherits fields from a sibling file, and CLI overrides apply last. Every run saves the resolved config and its SHA-256 hash. The commands below use the HF generation backend on a CUDA GPU. The main configs default to Linux colocated vLLM on the cluster. Each long P0 GRPO config requests 256 completions per optimizer step, so use the cluster for the full experiment.

```bash
# E0: frozen validation baseline and 150-step starter GRPO reproduction
python -m grpo_arith --config configs/e0_base.json
python -m grpo_arith --config configs/e0_starter.json
python -m grpo_arith --config configs/e0_base.json --adapter runs/e0_starter/adapter --output-dir runs/e0_starter_val

# E1: base pass rates on train.csv, 16 samples per question at temperature 1
python -m grpo_arith --config configs/e1_profile.json

# E2: compare the supervised warm start after one and two epochs
python -m grpo_arith --config configs/e2_sft.json
python -m grpo_arith --config configs/e2_sft2.json
python -m grpo_arith --config configs/e0_base.json --adapter runs/e2_sft/adapter --output-dir runs/e2_sft_val
python -m grpo_arith --config configs/e0_base.json --adapter runs/e2_sft2/adapter --output-dir runs/e2_sft2_val

# E1: remeasure train pass rates from the one-epoch E2 model used below
python -m grpo_arith --config configs/e1_profile.json --adapter runs/e2_sft/adapter --output-dir runs/e1_sft_profile

# E3/E4: same SFT adapter, measured profile, seed and update budget for each reward
python -m grpo_arith --config configs/e3_grpo.json --no-use-vllm
python -m grpo_arith --config configs/e4a_format.json --no-use-vllm
python -m grpo_arith --config configs/e4b_random.json --no-use-vllm
python -m grpo_arith --config configs/e0_base.json --adapter runs/e3_grpo/adapter --output-dir runs/e3_val
python -m grpo_arith --config configs/e0_base.json --adapter runs/e4a_format/adapter --output-dir runs/e4a_val
python -m grpo_arith --config configs/e0_base.json --adapter runs/e4b_random/adapter --output-dir runs/e4b_val
```

E0 reproduces the starter training settings, including its 64-token training rollouts. The common 128-token evaluation makes cross-experiment comparisons consistent. To reproduce the original starter's 64-token evaluation, use `python baseline.py predict --adapter runs/e0_starter/adapter --data validation.csv --output starter_64.csv`.

E3 uses Dr. GRPO with exact-match reward, G=8, temperature 1, no KL penalty, and no division by the group's reward standard deviation. The pass-rate curriculum retains around 10% of perfect training rows for replay and doubles rows with pass rates from 0.1 through 0.9. E4a assigns one point for valid formatting and E4b samples independent Bernoulli(0.5) rewards. The optional process reward adds up to 0.2 for correct intermediate arithmetic when the final answer matches. E3/E4 use the one-epoch SFT checkpoint and a single offline profile by default. If validation selects the two-epoch checkpoint, regenerate its profile and pass the same `--adapter` and `--profile-path` overrides to all three runs.

## Reproduce the final model

From a fresh clone, place the provided `train.csv`, `validation.csv`, and `test.csv` at the repository root and use the project's model cache/environment. E2 SFT and E1 profiling use seed 42; the exact-reward and format-only P1 GRPO runs use rollout seed 43. These commands reproduce the one-epoch E2 parent and E1 pass-rate profile, then the exact-reward P1 GRPO run. The P1 config's historical adapter/profile paths are overridden so no dated run directory is required. On NYU HPC, use the commands in the project environment and keep long runs in Slurm jobs.

```bash
python -m grpo_arith --config configs/e2_sft.json --output-dir runs/e2_sft --no-use-vllm
python -m grpo_arith --config configs/e1_profile.json --adapter runs/e2_sft/adapter --output-dir runs/e1_sft_profile --no-use-vllm
python -m grpo_arith --config configs/p1_e3_seed43.json --adapter runs/e2_sft/adapter --profile-path runs/e1_sft_profile/profile.json --output-dir runs/p1_e3_seed43 --no-use-vllm
```

The seed-43 P1 config runs 50 steps and saves every 5 steps. Evaluate the selected step 10 on the full validation split and official test order with the same HF greedy protocol:

```bash
python -m grpo_arith --config configs/e0_base.json --adapter runs/p1_e3_seed43/trainer/checkpoint-10 --data validation.csv --output-dir runs/p1_e3_seed43/validation/step-10 --no-use-vllm
python -m grpo_arith --config configs/e0_base.json --adapter runs/p1_e3_seed43/trainer/checkpoint-10 --data test.csv --output-dir runs/p1_e3_seed43/test/step-10 --no-use-vllm
python -m grpo_arith.submission runs/p1_e3_seed43/test/step-10
```

The format-only P1 seed-43 control uses the same E2 parent and E1 profile; its config has the same historical paths, so override both:

```bash
python -m grpo_arith --config configs/p1_e4a_seed43.json --adapter runs/e2_sft/adapter --profile-path runs/e1_sft_profile/profile.json --output-dir runs/p1_e4a_seed43 --no-use-vllm
```

The controlled q/v rank-8 variation starts with its own one-epoch SFT adapter and uses the E1 profile from the broad-LoRA E2 parent, as in the experiment. The config's historical profile path is overridden:

```bash
python -m grpo_arith --config configs/p1_qv8_sft.json --output-dir runs/p1_qv8_sft --no-use-vllm
python -m grpo_arith --config configs/p1_qv8_e3_seed43.json --adapter runs/p1_qv8_sft/adapter --profile-path runs/e1_sft_profile/profile.json --output-dir runs/p1_qv8_e3_seed43 --no-use-vllm
```

For the format-only and q/v controls, evaluate checkpoints 10, 25, and 50 on validation and test using their respective checkpoint roots (`runs/p1_e4a_seed43/trainer` and `runs/p1_qv8_e3_seed43/trainer`):

```bash
for step in 10 25 50; do
  python -m grpo_arith --config configs/e0_base.json --adapter "CHECKPOINT_ROOT/checkpoint-$step" --data validation.csv --output-dir "CONTROL_RUN/validation/step-$step" --no-use-vllm
  python -m grpo_arith --config configs/e0_base.json --adapter "CHECKPOINT_ROOT/checkpoint-$step" --data test.csv --output-dir "CONTROL_RUN/test/step-$step" --no-use-vllm
done
```

Replace `CHECKPOINT_ROOT` and `CONTROL_RUN` with the corresponding paths above. The final selected adapter and 600-row submission are also committed under [`final/`](final/). The P1 step-10/25 LoRA average reported in the paper can be recreated with `python reports/average_adapters.py <step-10-adapter> <step-25-adapter> <output-directory>`; it tied validation accuracy and predictions with step 10 and was not selected.

### Five-step smoke test

The laptop smoke test scored 13/30 for the frozen base, 13/30 after SFT and 16/30 after continuing with GRPO. See the [measured runs, CPU test output and difficulty breakdown](reports/smoke/README.md).

```bash
python -m grpo_arith --config configs/smoke_base.json
python -m grpo_arith --config configs/smoke_sft.json
python -m grpo_arith --config configs/smoke_grpo.json
python -m grpo_arith --config configs/smoke_predict.json
python -m grpo_arith --config configs/smoke_base.json --adapter runs/smoke_sft/adapter --output-dir runs/smoke_sft_val
```

### Report figures and submission

```bash
python -m grpo_arith.plots --runs runs --output-dir runs/figures
python -m grpo_arith --config configs/e0_base.json --adapter runs/e3_grpo/adapter --data test.csv --output-dir runs/submission
```

Replace the example E3 path with the actual validation-selected GRPO adapter. Preserve it in `final_adapter/` and retain its generated submission CSV for grading. The same prediction command accepts a fresh CSV containing `id,expression`. The TA can run it without difficulty or answer columns. Submit only the generated `id,answer` CSV to Kaggle.

Each completed stage writes `config.json`, `stats.json`, and `history.json` under its output directory. Training saves PEFT weights to `adapter/`. Profiling saves `profile.json`. Prediction saves `submission.csv` and `traces.jsonl`. The figures command writes the training reward, zero-variance group fraction, completion length, and validation table and figure. Open [the results notebook](notebooks/results.ipynb) in a kernel with the project dependencies to inspect comparisons, compute usage, and representative model outputs.

For a local notebook kernel, install `ipykernel==6.29.5` into the project environment and select that interpreter in Jupyter or VS Code. A fresh checkout of the notebook loads the checked-in smoke evidence. For the design choices behind the implementation, see the [decision log](docs/implementation-codex.md).

## Sources and attribution

- The NYU Deep Learning Fall 2026 starter supplied the splits, baseline script, prompt, parser, and starter reward.
- The experiment implementation uses Hugging Face's trainers and PEFT adapters. [TRL 0.18.1 GRPOTrainer](https://huggingface.co/docs/trl/v0.18.1/grpo_trainer) · [PEFT LoRA](https://huggingface.co/docs/peft/v0.15.0/en/package_reference/lora) · [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- GRPO and the loss ablation draw on [DeepSeekMath](https://arxiv.org/abs/2402.03300) and [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783).
- The trainable budget allocation and data-reweighting experiments draw on [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) and [DAPO](https://arxiv.org/abs/2503.14476). The random-reward control is motivated by [Spurious Rewards](https://arxiv.org/abs/2506.10947). The [design report](reports/小模型%20GRPO%20算术推理调研.md) records additional sources and hypotheses.
- OpenAI Codex and coding agents in Orca assisted with implementing, documenting, and testing this project. Model completions for evaluation and submission use the specified Qwen model.
