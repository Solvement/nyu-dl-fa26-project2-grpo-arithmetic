# P0 arithmetic reasoning on NYU HPC

**Exact-reward GRPO, checkpoint 50, scored 298/300 (99.33%).** It answered every easy and medium question correctly and 98/100 hard questions. One epoch of trace SFT scored 297/300. On those same 300 questions, GRPO corrected two SFT errors and introduced one. All four exact-reward checkpoints tied on total accuracy.

## Validation and compute

Each difficulty has 100 questions. The checkpoint rule uses the highest overall validation score and breaks ties toward the earliest numbered checkpoint. All experiments used seed 42. All reported training and validation jobs used one NVIDIA A100-SXM4-40GB. Wall time is the application timer. Peak memory is PyTorch's peak allocated GiB in the reporting process. Slurm GPU-hours include job startup and teardown.

| Model | Checkpoint | Correct / 300 | Easy | Medium | Hard | Trainable params | Stage wall (s) | Peak (GiB) | Stage GPU-h | Selected eval GPU-h |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen Qwen | Base | 139 (46.33%) | 96 | 40 | 3 | 0 | 30.6 | 0.96 | 0.0156 | Included |
| Starter GRPO | 150 | 138 (46.00%) | 96 | 40 | 2 | 540,672 | 306.2 | 1.18 | 0.0922 | 0.0164 |
| Trace SFT | 1 epoch | 297 (99.00%) | 100 | 100 | 97 | 964,608 | 103.5 | 2.88 | 0.0356 | 0.0436 |
| Trace SFT | 2 epochs | 294 (98.00%) | 99 | 98 | 97 | 964,608 | 191.0 | 2.88 | 0.0600 | 0.0414 |
| E3 exact GRPO | 50 | 298 (99.33%) | 100 | 100 | 98 | 964,608 | 2,813.2 | 12.81 | 0.7892 | 0.0414 |
| E4a format GRPO | 50 | 297 (99.00%) | 100 | 100 | 97 | 964,608 | 2,804.0 | 13.23 | 0.7867 | 0.0425 |
| E4b random GRPO | 50 | 293 (97.67%) | 99 | 100 | 94 | 964,608 | 2,870.7 | 13.23 | 0.8056 | 0.0414 |

The frozen row measures inference. Each trained row measures its own complete fit, including 200 steps for each matched reward arm. The project recorded **9.2503 A100 GPU-hours across 58 allocations**, including the initial 195-step attempt, the corrected fits, smoke, validation and private test inference. Shared SFT and the two profiles each count once. Validation used one HF greedy completion, the same prompt and parser, a 128-token cap, and repetition penalty 1.0. Training and profiling used only the 1,800 official training questions. [All evaluation counts](validation_scores.csv) · [Slurm job accounting](../../hpc/experiments.md)

## Checkpoint candidates

Each cell gives the overall count out of 300 followed by easy, medium and hard counts out of 100. The format-only step-50 policy had the same three wrong validation IDs as SFT. The random-reward policy lost five previously correct answers and recovered one at step 50.

| Step | E3 exact | E4a format | E4b random |
| ---: | --- | --- | --- |
| 50 | **298 · 100 / 100 / 98** | **297 · 100 / 100 / 97** | **293 · 99 / 100 / 94** |
| 100 | 298 · 100 / 100 / 98 | 296 · 100 / 100 / 96 | 293 · 98 / 100 / 95 |
| 150 | 298 · 100 / 100 / 98 | 297 · 100 / 100 / 97 | 288 · 99 / 100 / 89 |
| 200 | 298 · 100 / 100 / 98 | 296 · 100 / 100 / 96 | 283 · 98 / 100 / 85 |

Validation scores determine this ordering. Each approval concerns one exact CSV. The candidate index provides its SHA-256 and private workspace path. [Matched candidates](candidates.csv) · [Earlier verified candidates](initial-candidates.csv)

## Training signal

All three reward arms used the selected one-epoch SFT adapter, the same 506 training entries from 387 distinct questions, eight sampled completions per prompt, temperature 1, learning rate 1e-5, beta 0 and Dr. GRPO without reward scaling. A group has zero reward variance when all eight completions receive the same reward.

| Training metric, averaged over 200 optimizer steps | E3 exact | E4a format | E4b random |
| --- | ---: | ---: | ---: |
| Mean reward | 0.9769 | 0.9997 | 0.5014 |
| Fraction of zero-variance groups | 90.33% | 99.78% | 0.80% |
| Mean completion tokens | 42.45 | 42.43 | 42.52 |

Exact-reward zero-variance groups increased from 65.0% in the first 20 steps to 98.6% in the final 20. Format reward saturated almost immediately. Random reward produced frequent within-group differences, yet its hard validation score fell from 94 at step 50 to 85 at step 200. The two E1 profiles show how much the warm start had already learned. On hard training questions, sampled exact match increased from 2.79% to 93.24%. [E1 histogram and counts](pass-rates.md) · [Per-step source data](training-history.csv)

![Reward, zero-variance group fraction, completion length and loss by optimizer step](training_curves.png)

## Five successes and all failures from E3 checkpoint 50

| Validation ID | Difficulty | Question | Model | Reference | Observation |
| --- | --- | --- | ---: | ---: | --- |
| 0000 | Easy | 69 − 41 | 28 | 28 | Correct subtraction |
| 0001 | Medium | 17 × 9 | 153 | 153 | Correct multiplication |
| 0003 | Hard | 66 × 78 − 26 | 5,122 | 5,122 | Correct partial products, addition and subtraction |
| 0002 | Easy | 79 − 78 | 1 | 1 | Correct one-digit difference |
| 0004 | Medium | 50 + 8 × 9 | 122 | 122 | Correct multiplication before addition |
| 0095 | Hard | 57 × 79 − 22 | 4,581 | 4,481 | Multiplication error. The first line gives 57 × 70 = 4,090. The correct product is 3,990. |
| 0108 | Hard | 78 × 97 − 68 | 7,598 | 7,498 | Subtraction error. The partial products and sum are correct. The trace gives 7,566 − 68 = 7,598. |

The selected model made two errors across all 300 questions. Both completions contained a parseable FINAL line. The two SFT errors that GRPO corrected were 0009 and 0137. The newly introduced error was 0095. [Exact model completions](representative_examples.csv)

## Smoke, recovery and reproduction

A100 job 55136 ran five SFT updates and five GRPO updates per backend from the same SFT adapter. The trainer reported 71.61 SFT steps/min, 16.30 GRPO steps/min with HF generation and 73.58 with colocated vLLM. Including startup, the two five-step GRPO stages ran at 10.14 and 9.12 steps/min respectively. The paired 50-row HF/vLLM greedy check on the same adapter agreed on 46/50 complete texts and 46/50 parsed answers. All validation and private test CSVs therefore use HF greedy decoding. Sampled P0 GRPO rollouts used vLLM.

The review fixes are in commit `db89c50`. They set greedy repetition penalty to 1.0, remove the redundant zero-product and zero-addition trace steps, and include the orchestrator's decision log as supplied. The initial three GRPO runs ended at optimizer step 195 because pinned TRL counted a partial prompt group that its sampler drops. The sampler-length fix is `6124a26`. The matched rerun used checkout `fa5e9d9`, the same SFT weights, seed and profile, and distinct directories. Each history records 200 updates and each of the twelve numbered checkpoints was evaluated. The three step-50 weight files matched the first attempt byte for byte. Across all seven candidates available from both attempts, the adapter files and test CSVs also matched byte for byte. [Reproduction commands](../../hpc/experiments.md) · [Decision log](../../docs/implementation-codex.md)

## Verification and submission status

The CPU suite finished with 54 passing tests and 14 dependency deprecation warnings. All twelve matched CSVs have the required 600 official test IDs in order, integer answers, a verified frozen adapter, one plain greedy completion per question, and a SHA-256 digest. The selected step-50 CSV has SHA-256 `3e3aff2017a823b0b88c45dab454e050e9fbfc6e770f99db04415a656af0eee6`. Four earlier Kaggle entries predated the approval clarification. Automatic uploads are disabled. No matched P0 candidate was submitted. [Historical submission ledger](../kaggle_submissions.md)

## P1 proposal for the coordinator

Repeat the exact-reward and format-only arms from the fixed SFT checkpoint with a second rollout seed and save steps 10, 25 and 50. Keep the inference protocol, training-only curriculum and 300 validation IDs fixed. Compare which questions change against SFT, especially hard multiplication and subtraction. One net question separates E3 from SFT at this seed, and E3's training reward continues rising after validation has plateaued. An early checkpoint and a second seed can test that result at lower cost than another 200-step run. P1 awaits the coordinator's choice.
