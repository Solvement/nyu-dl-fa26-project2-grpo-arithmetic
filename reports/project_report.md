# Can a 0.5B Language Model Learn Arithmetic by GRPO?

**NYU Deep Learning Project 2 · Fall 2026**

**Kaiwen Yang (solo)**

**Repository:** [Solvement/nyu-dl-fa26-project2-grpo-arithmetic](https://github.com/Solvement/nyu-dl-fa26-project2-grpo-arithmetic)

**Kaggle:** Team `Kevin_1220` (username `kevin1220`), competition `nyu-dl-f26-project-2`

## Overview and findings

We study whether supervised trace warm-starting followed by Group Relative Policy Optimization (GRPO) improves exact arithmetic accuracy for Qwen2.5-0.5B-Instruct under a one-million-trainable-parameter cap. On the fixed 300-question validation set, a one-epoch LoRA trace-SFT adapter reached 297/300 (99.00%). In P0 (rollout seed 42), exact-answer GRPO reached 298/300 at steps 50–200. The independent P1 rollout seed 43 reached 299/300 at step 10, fixing two SFT errors with no regression; by step 50 it scored 298/300, fixing the same two and regressing one. Thus both seeds show a small positive exact-reward gain at step 50, while the best checkpoint gains one to two questions depending on seed and step. Format-only GRPO did not improve on SFT in either seed. The large gain comes from the SFT warm start; exact-reward GRPO adds a small, checkpoint-sensitive improvement.

The final Kaggle submission is P1 exact reward, rollout seed 43, step 10 (299/300 validation, public score **0.98888**). The best public score among uploads is **0.99444**, from P0 E3 steps 50 and 150 (each 298/300 validation). The public split contains 180 rows, so one row changes the score by about 0.0056. Selection is based on all 300 validation questions, not the public leaderboard; the final private-leaderboard score will be added after the competition closes.

## Method

### Data, task, and evaluation

The official dataset has 1,800 labeled training questions, 300 labeled validation questions, and 600 unlabeled test questions, with 100 questions per difficulty level in each split. Training and stochastic profiling use only training rows. Validation is used for model selection and is never included in fitting. Each score is exact answer accuracy, overall and by difficulty.

Every evaluation uses the same fixed chat prompt and answer parser, one plain greedy completion, and a 128-new-token maximum. The parser reads the final integer from the separate `FINAL:` line; malformed or missing answers count as incorrect. Test predictions are parsed from model completions and retain the official test row order. No calculator, symbolic solver, additional arithmetic labels, multiple samples, reranking, or ensemble is used at inference.

### Adaptation and training

The frozen starting model is Qwen2.5-0.5B-Instruct. The main configuration applies rank 2 to MLP gate/up/down and rank 1 to attention query/key/value/output across all 24 transformer layers (964,608 trainable parameters; 0.193% of the model, below the 1M cap). Its advantage is broad adaptation across attention and feed-forward transformations within the budget; its cost is less rank per projection and a more complex adapter. The starter configuration adapts only query/value projections at rank 8 (540,672 parameters), a simpler and more concentrated configuration that leaves other transformations fixed. Because the starter reproduction also changes the training recipe, it is not a controlled LoRA comparison. We also ran a matched q/v rank-8 variation with the same training data, SFT duration, exact reward, rollout seed 43, and GRPO schedule; its available step-25 and step-50 results are reported below.

The SFT warm start uses the trace generator in `grpo_arith/traces.py`. It produces traces only from the 1,800 provided training expressions and their provided answers; it adds no questions and uses no validation or test examples. Two epochs scored lower, 294/300 versus 297/300, so the one-epoch adapter is the fixed parent for all reward arms. The selected P0 GRPO recipe samples eight completions per prompt at temperature 1, uses batch size 8, gradient accumulation 32, learning rate 1e-5, zero KL coefficient, Dr. GRPO loss, no reward scaling, and a 128-token completion cap. G=8 yields within-prompt comparisons at the cost of eight rollouts; temperature 1 adds diversity and variance. Zero KL permits adaptation but removes an explicit constraint to stay near the SFT parent. The token cap limits long traces but could truncate a difficult solution. The fixed recipe enables matched reward comparisons; tradeoffs include high zero-variance frequency under exact reward and relatively few optimizer updates. The curriculum reweights training questions using the training-only sampled pass-rate profile. Runs use seed 42 and a single NYU HPC NVIDIA A100-SXM4-40GB. The corrected 200-step training runs took 47:12-48:20 Slurm elapsed per arm (about 0.79-0.81 A100 GPU-hours).

We compare three reward designs under matched initialization and hyperparameters: exact reward (1 for a correct answer, 0 otherwise), format-only reward (1 for valid answer format, 0 otherwise), and random Bernoulli reward (a diagnostic control). Exact reward aligns feedback with evaluation but most groups soon have zero reward variance. Format reward saturates without distinguishing arithmetic correctness. Random reward creates variance but is unaligned and performs poorly. These controls show the tradeoff between informative group variance and task relevance. The independently reproduced starter baseline instead uses q/v rank 8, G=4, 64 tokens, and a small KL penalty.

## Results

| Model | Overall | Easy | Medium | Hard | Trainable parameters | Training time; GPU |
|---|---:|---:|---:|---:|---:|---|
| Frozen base | 139/300 (46.33%) | 96/100 | 40/100 | 3/100 | 0 | Not trained |
| Supplied GRPO starter, reproduced at step 150 | 138/300 (46.00%) | 96/100 | 40/100 | 2/100 | 540,672 | 5:32; A100-SXM4-40GB |
| One-epoch trace SFT | 297/300 (99.00%) | 100/100 | 100/100 | 97/100 | 964,608 | 2:08; A100-SXM4-40GB |
| Two-epoch trace SFT | 294/300 (98.00%) | 99/100 | 98/100 | 97/100 | 964,608 | 3:36; A100-SXM4-40GB |
| E3 exact reward, step 50 (selected P0) | **298/300 (99.33%)** | **100/100** | **100/100** | **98/100** | 964,608 | 47:21; A100-SXM4-40GB |
| E4a format reward, step 50 | 297/300 (99.00%) | 100/100 | 100/100 | 97/100 | 964,608 | 47:12; A100-SXM4-40GB |
| E4b random reward, step 50 | 293/300 (97.67%) | 99/100 | 100/100 | 94/100 | 964,608 | 48:20; A100-SXM4-40GB |
| P1 exact reward, seed 43, step 10 (selected final) | **299/300 (99.67%)** | **100/100** | **100/100** | **99/100** | 964,608 | 15:09 total for 50-step run; A100-SXM4-40GB |

All exact-reward checkpoints (50/100/150/200) scored 298/300; format-only checkpoints scored 297 at steps 50 and 150, and random-reward scores fell from 293 at step 50 to 283 at step 200. The selected exact-reward checkpoint is chosen by overall validation accuracy, with earliest checkpoint as tie-break. It corrects SFT's IDs 0009 and 0137 and changes SFT's correct answer on ID 0095 to a wrong answer. Every selected E3 output is parseable, so its two failures are arithmetic errors rather than formatting failures.

**P1 second-seed replication.** The exact-reward and format-only arms were rerun from the same fixed one-epoch SFT adapter using rollout seed 43. Both arms use the P0 recipe and the same 300 validation IDs; checkpoint tables below report per-question changes against the SFT parent.

| Arm / checkpoint | Overall | Easy | Medium | Hard | Changed vs. SFT (fixed IDs) | Total time for 50-step run; GPU |
|---|---:|---:|---:|---:|---|---|
| Exact, step 10 | **299/300 (99.67%)** | 100/100 | 100/100 | 99/100 | Fixed 0009, 0137; none regressed | 15:09 run total; A100-SXM4-40GB |
| Exact, step 25 | 299/300 (99.67%) | 100/100 | 100/100 | 99/100 | Fixed 0009, 0137; none regressed | 15:09 run total; A100-SXM4-40GB |
| Exact, step 50 | 298/300 (99.33%) | 100/100 | 100/100 | 98/100 | Fixed 0009, 0137; regressed 0095 | 15:09 run total; A100-SXM4-40GB |
| Format-only, step 10 | 297/300 (99.00%) | 100/100 | 100/100 | 97/100 | No prediction changes; errors 0009, 0108, 0137 remain | 14:47 run total; A100-SXM4-40GB |
| Format-only, step 25 | 296/300 (98.67%) | 100/100 | 99/100 | 97/100 | Fixed 0137; regressed 0105 | 14:47 run total; A100-SXM4-40GB |
| Format-only, step 50 | 297/300 (99.00%) | 100/100 | 100/100 | 97/100 | No prediction changes; errors 0009, 0108, 0137 remain | 14:47 run total; A100-SXM4-40GB |

The format-only step-50 validation was rerun locally on an NVIDIA GeForce RTX 5060 Laptop GPU because its A100 evaluation job remained queued; the same HF greedy protocol and full validation split were used.

The P0 E3 steps 50 and 150 each received the highest public score, 0.99444. The final submission remains P1 exact-reward step 10, selected by its 299/300 score over all validation IDs; its public score is 0.98888. Public scores are a secondary check. The final private-leaderboard score will be added after competition close; the committed adapter and submission are identified in [`final/README.md`](../final/README.md).

The controlled q/v rank-8 variation uses 540,672 trainable parameters. Its SFT parent scored three questions below the broad-LoRA SFT parent; GRPO step 50 added one question over its own parent but remained below the main method. The step-10 validation job produced no result by report cutoff, so no step-10 score is claimed.

| q/v rank-8 checkpoint | Overall | Easy | Medium | Hard | Parameters | Training time; GPU |
|---|---:|---:|---:|---:|---:|---|
| One-epoch SFT parent | 294/300 (98.00%) | 99/100 | 99/100 | 96/100 | 540,672 | 1:42; A100-SXM4-40GB |
| Exact reward, seed 43, step 25 | 294/300 (98.00%) | 99/100 | 99/100 | 96/100 | 540,672 | 12:48 total (1:42 SFT + 11:06 50-step GRPO); A100-SXM4-40GB |
| Exact reward, seed 43, step 50 | 295/300 (98.33%) | 99/100 | 99/100 | 97/100 | 540,672 | 12:48 total (1:42 SFT + 11:06 50-step GRPO); A100-SXM4-40GB |

We audited the generated traces for all twelve P0 test candidates (7,200 completions total). Every completion ended with `finish_reason=stop`, every answer parsed, and the longest completion was 77 characters, well below the 128-token cap. The hidden test labels are unavailable, so this audit rules out observed formatting and truncation failures but cannot identify test-set arithmetic errors.

## Training signal and qualitative analysis

![P0 and P1 reward, zero-variance group fraction, completion length, and loss over training](training_curves.png)

Across 200 steps, exact reward averaged 0.9769 and 90.33% of groups had zero reward variance; zero-variance groups increased from 65.0% in the first 20 steps to 98.6% in the last 20. Format reward averaged 0.9997 with 99.78% zero-variance groups. Random reward averaged 0.5014 with only 0.80% zero-variance groups but its hard accuracy declined substantially. Extra variance alone was not enough: feedback must identify correct arithmetic.

**Representative successes:** validation ID 0004 (medium), `50 + 8 × 9`, is solved as `50 + 72 = 122`, demonstrating the expected multiplication-before-addition order. On hard ID 0003, `66 × 78 − 26`, E3 produces the correct partial products, sum (5,148), and subtraction (5,122), then `FINAL: 5122`. ID 0006 (hard), `(75 − 23) × 7`, is also solved correctly as `52 × 7 = 364`, preserving the parenthesized subtraction before multiplication.

**Failure 1 (P0 and P1 step 50):** ID 0095, `57 × 79 − 22`. The trace computes the tens partial product as `57 × 70 = 4090` rather than 3990, leading to the wrong final answer 4581 instead of 4481. This is a multiplication place-value error. P1 step 10 corrects it, but the later checkpoint regresses it.

**Failure 2:** ID 0108, `78 × 97 − 68`. Both partial products and their sum are correct, but the trace says `7566 − 68 = 7598`; the correct answer is 7498. This is a subtraction error after correct multiplication. Both errors appear within the generation limit and include a parseable final line. Neither selected validation error was truncated; both finished with the normal `stop` reason.

### Lessons learned

SFT explains most of the accuracy gain, and extra SFT epochs hurt on this validation set. Exact reward often gives all completions in a group the same reward, limiting the useful GRPO signal; format reward saturates without teaching arithmetic. Early checkpoints can outperform later ones, so checkpoint selection on the full fixed validation set matters. Matched controls are needed to attribute gains to LoRA placement or reward design; the starter reproduction alone is confounded. We also found and corrected evaluation-path mismatches during development: HF and vLLM differed on parsed answers in a 50-row parity check, so all reported scores use the same HF greedy path.

## Limitations and next steps

The P1 replication supports a positive but small exact-reward contribution: both seeds score one question above SFT at step 50, while the best checkpoint is one question above SFT in P0 and two above in P1. Format-only reward remains at or below the SFT baseline, so format compliance alone does not explain the gain. The selected P1 policy has one remaining validation error, ID 0108, a final subtraction error after correct multiplication. Its 600 test completions all stopped normally, parsed as integers, and stayed below the 128-token generation limit; hidden labels prevent measuring test arithmetic accuracy. Our two-epoch SFT trial scored lower than one epoch (294/300 versus 297/300). Trace formatting and inference-time repair were not changed because all audited completions were valid and the assignment permits only one plain greedy completion with no tools. A 50/50 LoRA parameter average of P1 steps 10 and 25 was also evaluated with the same 300-question HF greedy protocol. It tied at 299/300 and produced exactly the same predictions as step 10, so the earlier checkpoint remains selected.

The supplied starter gives no improvement over the frozen base in this reproduction. The SFT warm start produces a large gain (+158/300). Exact-reward GRPO is positive in both rollout seeds: each seed is +1 question over SFT at step 50, while the best checkpoints gain +1 in P0 and +2 in P1. The effect is small and checkpoint-sensitive; SFT accounts for most of the observed performance, with GRPO providing a modest repeatable increment in these two seeds.

## References

1. DeepSeek-AI et al. “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.” arXiv:2402.03300, 2024. [arXiv](https://arxiv.org/abs/2402.03300).
2. Hu et al. “LoRA: Low-Rank Adaptation of Large Language Models.” ICLR 2022, arXiv:2106.09685. [arXiv](https://arxiv.org/abs/2106.09685).
3. Qwen Team. “Qwen2.5 Technical Report.” arXiv:2412.15115, 2024. [arXiv](https://arxiv.org/abs/2412.15115).
4. Hugging Face. “TRL: GRPO Trainer documentation,” version 0.18.1. [Documentation](https://huggingface.co/docs/trl/v0.18.1/en/grpo_trainer).
5. NYU Deep Learning Project 2 assignment and supplied starter code, Fall 2026 (`baseline.py`, `reward.py`, and the reference Colab notebook, which were reused for the starter reproduction and fixed prompt/parser).
6. OpenAI. “Codex.” Coding assistant used for implementation and documentation. [Product page](https://openai.com/codex/).
7. Anthropic. “Claude.” Coding assistant used through Orca for implementation review. [Product page](https://www.anthropic.com/claude-code).

## Reproducibility and artifacts

Code, configurations, commands, decisions and the exact inference script (`grpo_arith/inference.py`) are in the linked public repository. The final P1 step-10 adapter and its 600-row submission CSV are committed under `final/`; their SHA-256 hashes are recorded in `final/README.md`. P0 results are in `reports/p0/README.md`. The P1 step-10/25 LoRA parameter average was generated with `reports/average_adapters.py`; it tied step 10 in validation accuracy and predictions and was not selected. A fresh-clone reproduction on an RTX 5060 Laptop GPU (PyTorch 2.7.1+cu128) reached 299/300 validation accuracy, matching the A100 result. Batch size 8 matched 597/600 answers in the A100-generated CSV; a full batch-size-1 run matched 596/600, fixing `test_0442` but changing `test_0123` and `test_0355` relative to the A100 output. `test_0384` and `test_0592` differed at both batch sizes. Both GPUs used BF16 and left padding. Since singleton batching reduced parity, the documented batch-8 inference path remains in place; the precise cause of the remaining hardware sensitivity is undetermined. The reported hardware was an A100-SXM4-40GB with PyTorch 2.6.0+cu124 for training and final CSV generation, and an RTX 5060 Laptop GPU with PyTorch 2.7.1+cu128 for the reproducibility check.
