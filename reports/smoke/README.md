# Local GPU smoke test · December 3, 2026

These Task A measurements used a greedy repetition penalty of 1.1 and included zero partial products in SFT traces. Task B uses plain greedy decoding at 1.0 and shorter targets for exact tens. The historical numbers below belong to the Task A protocol.

The first 30 official validation rows contained 9 easy, 12 medium and 9 hard questions. All 90 completions across the three evaluations passed the fixed parser. The source data, seed 42, batch size 4, prompt, parser, and 128-token greedy protocol were identical for all three policies.

| Policy | Overall | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| Frozen base | 13/30 (43.3%) | 8/9 | 5/12 | 0/9 |
| SFT, five updates | 13/30 (43.3%) | 1/9 | 6/12 | 6/9 |
| Same SFT adapter + five GRPO updates | 16/30 (53.3%) | 1/9 | 7/12 | 8/9 |

The SFT-only score matched the base on this subset. Its hard-question gains coincided with seven fewer correct easy answers. Continuing with GRPO added three correct answers compared with SFT alone. Full 300-row validation and matched controls are pending.

| Step | SFT loss | GRPO loss | Mean exact reward | Zero-variance group fraction | Mean generated tokens |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.4483 | −0.1035 | 0.5 | 0 | 34.5 |
| 2 | 0.2753 | 0 | 1 | 1 | 17 |
| 3 | 0.1248 | 0 | 1 | 1 | 17 |
| 4 | 0.0350 | 0 | 0 | 1 | 23.5 |
| 5 | 0.0419 | 0 | 0 | 1 | 73 |

Training used one NVIDIA GeForce RTX 5060 Laptop GPU, compute capability 12.0, and PyTorch 2.7.1+cu128. The SFT run took 10.1 seconds with 1.435 GiB peak PyTorch allocations. GRPO took 24.8 seconds with 1.222 GiB peak allocations. Both trained 964,608 LoRA parameters. CPU/meta PEFT checks measured 540,672 for the starter configuration. The frozen base had zero trainable parameters.

The smoke GRPO run used two completions per prompt and uniform sampling from the training split. Only the first group had unequal rewards. The main experiment uses eight completions and a measured pass-rate curriculum. The five-step run is too short to estimate the main recipe’s generalization.

## Verification

```text
........................................                                 [100%]
40 passed in 13.26s
```

Pytest ran with CUDA hidden and the model cache offline. It covered the starter parser, reward variants, train/held-out split disjointness, real PEFT parameter counts, SFT masking and inference protocol. All 1,800 training traces fit in 14–62 tokens with the official tokenizer. A repeat five-step SFT fit produced the same adapter weight checksum.

The directory contains the resolved configs, complete step histories and validation completions. Figures are reproducible with `python -m grpo_arith.plots --runs reports/smoke --output-dir runs/figures`. See the [validation table](figures/validation.csv), [validation plot](figures/validation.png) and [training curves](figures/training.png).

The cluster scripts passed Bash syntax checks and their P0 submission commands were dry-run with a local stand-in for Slurm. The pinned Python stack resolved for Linux x86-64 and Python 3.11. Cluster execution, real vLLM parity, full P0 results and a Kaggle score remain pending.

An anonymous fresh checkout passed the same 40 CPU tests in 9.75 seconds. All three notebook code cells executed using the published smoke evidence. A separate one-step laptop check of the starter GRPO config loaded 540,672 trainable parameters and completed in 9.19 seconds. The existing OOD Files view confirmed the default CUDA image and overlay template. The [decision log](../../docs/implementation-codex.md) records the observed paths.

## Repository map

```text
README.md                         setup, rules and reproducible commands
baseline.py, reward.py            original starter and fixed parser
baseline_fall26.ipynb             original Colab notebook
train.csv, validation.csv, test.csv, sample_submission.csv
configs/                          P0 experiments and local smoke configs
grpo_arith/
  __main__.py, runtime.py         CLI, resolved configs and measurements
  data.py, traces.py, rewards.py  train-only inputs and reward functions
  model.py, sft.py, grpo.py       frozen Qwen base and LoRA training
  inference.py, predict.py        shared generation and exact inference
  profile.py, plots.py            train pass rates and report figures
tests/                            CPU and meta-device verification
hpc/                              Slurm runbook, P0 commands and scripts
notebooks/results.ipynb           executable results notebook
reports/smoke/                    measured smoke histories, CSVs and figures
reports/, research_notes/         research design and supporting notes
docs/implementation-codex.md      append-only implementation decisions
requirements.txt, pytest.ini      runtime pins and test settings
```
