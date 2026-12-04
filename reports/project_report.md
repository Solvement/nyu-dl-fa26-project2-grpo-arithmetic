# Can a 0.5B Language Model Learn Arithmetic by GRPO?

**NYU Deep Learning Project 2 · Fall 2026**  
**Team member:** Kaiwen Yang (solo)  
**Code:** [Solvement/nyu-dl-fa26-project2-grpo-arithmetic](https://github.com/Solvement/nyu-dl-fa26-project2-grpo-arithmetic)
**Kaggle:** Team `Kevin_1220` (username `kevin1220`), competition `nyu-dl-f26-project-2`

## Overview and findings

We study whether supervised trace warm-starting followed by Group Relative Policy Optimization (GRPO) improves exact arithmetic accuracy for Qwen2.5-0.5B-Instruct under a one-million-trainable-parameter cap. On the fixed 300-question validation set, a one-epoch LoRA trace-SFT adapter reached 297/300 (99.00%). Exact-answer GRPO reached 298/300 (99.33%) at every saved checkpoint from steps 50 to 200. It fixed two SFT errors and introduced one, a net gain of one question. Format-only GRPO reached 297/300 at its best checkpoints; a random-reward control degraded to 283/300 by step 200. These results show that the warm start accounts for almost all of the observed improvement; the incremental GRPO gain is small and needs replication across rollout seeds.

The highest P0 test candidate, E3 step 50, received a public Kaggle score of **0.99444**. Four other P0 candidates were also uploaded; the latest submission ledger records their public scores. Public leaderboard values are a secondary check; model selection uses all 300 labeled validation examples.

## Method

### Data, task, and evaluation

The official dataset has 1,800 labeled training questions, 300 labeled validation questions, and 600 unlabeled test questions, with 100 questions per difficulty level in each split. Training and stochastic profiling use only training rows. Validation is used for model selection and is never included in fitting. Each score is exact answer accuracy, overall and by difficulty.

Every evaluation uses the same fixed chat prompt and answer parser, one plain greedy completion, and a 128-new-token maximum. The parser reads the final integer from the separate `FINAL:` line; malformed or missing answers count as incorrect. Test predictions are parsed from model completions and retain the official test row order. No calculator, symbolic solver, additional arithmetic labels, multiple samples, reranking, or ensemble is used at inference.

### Adaptation and training

The frozen starting model is Qwen2.5-0.5B-Instruct. All reported trained variants use LoRA in all 24 transformer layers. The starter configuration adapts query/value projections at rank 8 (540,672 trainable parameters). The main configuration applies rank 2 to MLP gate/up/down and rank 1 to attention query/key/value/output (964,608 parameters; 0.193% of the 0.5B model, below the 1M cap). The more distributed low-rank allocation fits the cap while adapting both attention and feed-forward transformations. A larger rank or broader placement could increase capacity, but would consume the fixed parameter budget and was not included in the controlled P0 comparison.

The SFT warm start uses the trace generator in `grpo_arith/traces.py`. It produces traces only from the 1,800 provided training expressions and their provided answers; it adds no questions and uses no validation or test examples. Two epochs scored lower, 294/300 versus 297/300, so the one-epoch adapter is the fixed parent for all reward arms. The selected P0 GRPO recipe samples eight completions per prompt at temperature 1, uses batch size 8, gradient accumulation 32, learning rate 1e-5, zero KL coefficient, Dr. GRPO loss, no reward scaling, and a 128-token completion cap. The curriculum reweights training questions using the training-only sampled pass-rate profile. Runs use seed 42 and a single NYU HPC NVIDIA A100-SXM4-40GB. The corrected 200-step training runs took 47:12–48:20 Slurm elapsed per arm (about 0.79–0.81 A100 GPU-hours).

We compare three reward designs under matched initialization and hyperparameters: exact reward (1 for a correct answer, 0 otherwise), format-only reward (1 for valid answer format, 0 otherwise), and random Bernoulli reward (a diagnostic control). Exact reward directly aligns training feedback with the evaluation metric, but nearly all groups soon have zero reward variance. Format-only reward saturates quickly and cannot distinguish correct from incorrect arithmetic. Random reward produces learning signal but does not align it with the task, and performs poorly. The results illustrate the tradeoff between informative group variance and a reward that measures the desired behavior. The initial starter baseline also uses query/value LoRA rank 8, G=4, 64 completion tokens and a small KL penalty; its independent reproduction is reported below.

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

All exact-reward checkpoints (50/100/150/200) scored 298/300; format-only checkpoints scored 297 at steps 50 and 150, and random-reward scores fell from 293 at step 50 to 283 at step 200. The selected exact-reward checkpoint is chosen by overall validation accuracy, with earliest checkpoint as tie-break. It corrects SFT's IDs 0009 and 0137 and changes SFT's correct answer on ID 0095 to a wrong answer. Every selected E3 output is parseable, so its two failures are arithmetic errors rather than formatting failures.

**P1 second-seed replication.** The exact-reward and format-only arms were rerun from the same fixed one-epoch SFT adapter using rollout seed 43. Both arms use the P0 recipe and the same 300 validation IDs; checkpoint tables below report per-question changes against the SFT parent.

| Arm / checkpoint | Overall | Easy | Medium | Hard | Changed vs. SFT (fixed IDs) |
|---|---:|---:|---:|---:|---|
| Exact, step 10 | [pending] | [pending] | [pending] | [pending] | [pending] |
| Exact, step 25 | [pending] | [pending] | [pending] | [pending] | [pending] |
| Exact, step 50 | [pending] | [pending] | [pending] | [pending] | [pending] |
| Format-only, step 10 | [pending] | [pending] | [pending] | [pending] | [pending] |
| Format-only, step 25 | [pending] | [pending] | [pending] | [pending] | [pending] |
| Format-only, step 50 | [pending] | [pending] | [pending] | [pending] | [pending] |

The highest-scoring P0 submission was E3 step 50, public Kaggle score 0.99444. P1 candidate selection and any later leaderboard entries use full validation accuracy; public Kaggle scores remain a secondary check. The committed final adapter and submission are identified in [`final/README.md`](../final/README.md).

We audited the generated traces for all twelve P0 test candidates (7,200 completions total). Every completion ended with `finish_reason=stop`, every answer parsed, and the longest completion was 77 characters, well below the 128-token cap. The hidden test labels are unavailable, so this audit rules out observed formatting and truncation failures but cannot identify test-set arithmetic errors.

## Training signal and qualitative analysis

![P0 reward, zero-variance group fraction, completion length, and loss over training](p0/training_curves.png)

Across 200 steps, exact reward averaged 0.9769 and 90.33% of groups had zero reward variance; zero-variance groups increased from 65.0% in the first 20 steps to 98.6% in the last 20. Format reward averaged 0.9997 with 99.78% zero-variance groups. Random reward averaged 0.5014 with only 0.80% zero-variance groups but its hard accuracy declined substantially. Extra variance alone was not enough: feedback must identify correct arithmetic.

**Representative success:** validation ID 0003, `66 × 78 − 26`. E3 produces the correct partial products, sum (5,148), and subtraction (5,122), then `FINAL: 5122`.

**Failure 1:** ID 0095, `57 × 79 − 22`. The trace computes the tens partial product as `57 × 70 = 4090` rather than 3990, leading to the wrong final answer 4581 instead of 4481. This is a multiplication place-value error.

**Failure 2:** ID 0108, `78 × 97 − 68`. Both partial products and their sum are correct, but the trace says `7566 − 68 = 7598`; the correct answer is 7498. This is a subtraction error after correct multiplication. Both errors appear within the generation limit and include a parseable final line. Neither selected validation error was truncated; both finished with the normal `stop` reason.

## Limitations and next steps

P0 is a single rollout seed with only a one-question net GRPO improvement; validation differences may reflect seed noise. There are only two errors in the selected validation policy, so failure-mode conclusions are necessarily narrow. The 0.99444 public score is based on the public subset and can differ from the private score. P1 tests whether the one-question gain appears under a second rollout seed and whether early checkpoints retain it. Planned error analysis will inspect invalid outputs, stop reasons and token-limit truncation, then prioritize cheap interventions: trace formatting, more SFT steps, reward shaping, and checkpoint averaging. Any candidate change will retain the single-greedy-completion protocol and be selected by the complete validation set.

The supplied starter gives no improvement over the frozen base in this reproduction. The SFT warm start produces a large gain (+158/300), whereas exact-reward GRPO adds one question over SFT. We therefore treat SFT as the main source of the current performance and GRPO as a promising but unconfirmed incremental contribution.

## References

1. DeepSeek-AI et al. “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.” arXiv:2402.03300, 2024. [arXiv](https://arxiv.org/abs/2402.03300).
2. Hu et al. “LoRA: Low-Rank Adaptation of Large Language Models.” ICLR 2022, arXiv:2106.09685. [arXiv](https://arxiv.org/abs/2106.09685).
3. Qwen Team. “Qwen2.5 Technical Report.” arXiv:2412.15115, 2024. [arXiv](https://arxiv.org/abs/2412.15115).
4. Hugging Face. “TRL: GRPO Trainer documentation,” version 0.18.1. [Documentation](https://huggingface.co/docs/trl/v0.18.1/en/grpo_trainer).
5. NYU Deep Learning Project 2 assignment and supplied starter code, Fall 2026 (`baseline.py`, `reward.py`, and the reference Colab notebook, which were reused for the starter reproduction and fixed prompt/parser).
6. OpenAI. “Codex.” Coding assistant used for implementation and documentation. [Product page](https://openai.com/codex/).
7. Anthropic. “Claude.” Coding assistant used through Orca for implementation review. [Product page](https://www.anthropic.com/claude-code).

## Reproducibility and artifacts

Code, configurations, commands, decisions and the exact inference script (`grpo_arith/inference.py`) are in the linked public repository. P0 results are in `reports/p0/README.md`. Private weights and per-row CSVs stay outside Git. Selected test CSV SHA-256: `3e3aff2017a823b0b88c45dab454e050e9fbfc6e770f99db04415a656af0eee6`.
