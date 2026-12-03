# GRPO / RLVR Algorithm Variants for Small LMs (≤1.5B), Applied to Qwen2.5-0.5B-Instruct + LoRA Arithmetic Task

Notes compiled 2026-12-03. Primary sources: arXiv papers, the TRL docs, and TRL GitHub release notes and source (`grpo_config.py` at tags v0.18.1 and v0.22.0, read directly through the GitHub API). Items from before 2025 are marked **[pre-2025]**.

## Q1. What do DAPO, Dr. GRPO, GSPO, REINFORCE++, RLOO, KL=0, multi-epoch, entropy fixes, and zero-advantage filtering each contribute? Which matter most for tiny models?

### Takeaway
In the large-model ablation DAPO's biggest single gain came from **dynamic sampling (zero-advantage group filtering/refill), +8 AIME points**. Clip-higher, token-level loss, and overlong shaping each added 1–6 points, and those gains depend on long completions or off-policy updates. In this setting (≤128-token answers, TRL with on-policy μ=1), the levers likely to matter are the ones that **create non-zero-advantage groups** (larger G, filtering or curriculum by pass rate) and **advantage normalization choices**. Clip-higher and GSPO have **no effect** unless training is off-policy (num_iterations>1).

### Cited Findings
**DAPO (ByteDance Seed / Tsinghua, arXiv 2503.14476, 2025)**
- Ablation on Qwen2.5-32B base, AIME24 avg@32: naive GRPO 30 → +overlong filtering 36 → +clip-higher 38 → +soft overlong punishment 41 → +token-level loss 42 → +dynamic sampling 50 (DeepSeek-R1-Zero-Qwen-32B reference: 47) — [DAPO](https://arxiv.org/html/2503.14476)
- Hyperparameters: ε_low=0.2, ε_high=0.28, G=16, lr 1e-6 constant with 20-step warmup, AdamW, prompt batch 512, 16 gradient updates per rollout step, **no KL term**, 16,384 + 4,096 soft-punish cache = 20,480 max tokens — [DAPO](https://arxiv.org/html/2503.14476)
- Dynamic sampling: oversample and drop prompts whose group accuracy is 0 or 1. The paper says it converges in fewer steps, and overall wall-clock is "not significantly affected" despite the extra generation — [DAPO](https://arxiv.org/html/2503.14476)

**Dr. GRPO ("Understanding R1-Zero-Like Training", Sea AI Lab, arXiv 2503.20783, 2025)**
- Finds two biases in GRPO: (a) response-level length bias from 1/|o_i|, which gives short correct answers larger updates and penalizes long wrong answers less; (b) question-level difficulty bias from dividing by group std, which upweights near-all-correct and near-all-wrong questions. Fix: drop both and normalize by a constant (the generation budget) — [Dr. GRPO](https://arxiv.org/html/2503.20783)
- Results: Oat-Zero-7B avg 51.4 (AIME24 43.3, MATH500 80.0); Oat-Zero-1.5B avg 42.1 (MATH500 74.2). The Dr. GRPO vs. GRPO comparison appears only as curves. Dr. GRPO stops runaway response-length growth and shortens **incorrect** responses — [Dr. GRPO](https://arxiv.org/html/2503.20783)
- Hyperparameters: G=8, lr 1e-6 constant, temperature 1.0, top-p 1.0, max length 3000, **KL 0.0**, clip 0.2, AdamW β=(0.9,0.95), wd 0, grad-clip 1.0, 1 inner epoch — [Dr. GRPO](https://arxiv.org/html/2503.20783)
- Template sensitivity: Qwen2.5-Math-1.5B avg 33.1 with no template vs. 24.2 with the Qwen template and 7.9 with the R1 template. Under RL, all templates converge to roughly 40% given a suitable question set — [Dr. GRPO](https://arxiv.org/html/2503.20783)

**GSPO (Qwen, arXiv 2507.18071, 2025)**
- Uses a sequence-likelihood importance ratio with sequence-level clipping. Claims better efficiency and performance than GRPO and stabilization of MoE RL. The abstract makes no small or dense-model claim — [GSPO](https://arxiv.org/abs/2507.18071)
- TRL notes that GSPO "only has an effect when training is slightly off-policy (`steps_per_generation > gradient_accumulation_steps` or `num_iterations > 1`)". Recommended ε=3e-4, ε_high=4e-4 — [TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index)

**Clipping and multi-epoch reuse (num_iterations = μ)**
- TRL: "When μ = 1 (default in TRL), the clipped surrogate objective simplifies to the original objective." So `epsilon`, `epsilon_high`, and GSPO's sequence ratio are inert at μ=1 with on-policy batching — [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- `num_iterations>1` reuses each generation batch for several updates (added v0.16.0) — [TRL v0.16.0 release](https://github.com/huggingface/trl/releases/tag/v0.16.0)

**KL = 0**
- TRL default became `beta=0.0` in v0.19.0, and the docs say "it has become common practice to exclude it". DAPO and Dr. GRPO both train without KL — [TRL v0.19.0](https://github.com/huggingface/trl/releases/tag/v0.19.0); [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer); [DAPO](https://arxiv.org/html/2503.14476); [Dr. GRPO](https://arxiv.org/html/2503.20783)
- With beta=0 the reference model is not loaded and no KL forward runs (v0.16.0) — [TRL v0.16.0](https://github.com/huggingface/trl/releases/tag/v0.16.0)
- SimpleRL-Zoo used a small KL coefficient of 1e-4 for 0.5B–14B models — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892)

**Advantage normalization variants**
- Lite PPO ("Tricks or Traps? Part I", arXiv 2508.08221, 2025): a minimal combination of two techniques lets critic-free policies learn with the vanilla PPO loss and beats GRPO and DAPO — [arXiv 2508.08221](https://arxiv.org/abs/2508.08221). TRL maps this to group-level mean plus batch-level std (`scale_rewards="batch"`) with token-level loss (`loss_type="dapo"`) — [TRL v0.22.0 release](https://github.com/huggingface/trl/releases/tag/v0.22.0); [TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index)
- REINFORCE++ (arXiv 2501.03262) uses global (batch) advantage normalization. In TRL it is `RLOOConfig(normalize_advantages=True)`, not a GRPOConfig flag — [TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index); [REINFORCE++](https://arxiv.org/abs/2501.03262)
- RLOO ("Back to Basics", arXiv 2402.14740 **[pre-2025]**) uses a leave-one-out baseline. TRL repro: `RLOOConfig(num_generations=2, beta=0.03, lr=1e-6, ...)` — [TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index)
- 2-GRPO ("It Takes Two: Your GRPO Is Secretly DPO", arXiv 2510.00977): G=2 retains 97.6% of G=16 performance using 12.5% of the rollouts and about 21% of the training time — [arXiv 2510.00977](https://arxiv.org/abs/2510.00977)

**Negative-sample reinforcement (arXiv 2506.01347, 2025)**
- Training only on negative samples (NSR) improves over the base model across Pass@k up to k=256 and often matches or beats PPO and GRPO. Positive-only (PSR) improves Pass@1 but hurts large-k because diversity drops. Recommends upweighting NSR. Models: Qwen2.5-Math-7B, Qwen3-4B, Llama-3.1-8B-Instruct — [arXiv 2506.01347](https://arxiv.org/abs/2506.01347)

**Entropy collapse**
- Entropy drops sharply early in RL, and performance saturates with it. The paper fits R = −a·e^H + b. Entropy change is driven by the covariance between log-prob and advantage, which stays mostly positive. Fixes: Clip-Cov and KL-Cov on high-covariance tokens — [arXiv 2505.22617](https://arxiv.org/abs/2505.22617)
- "Beyond the 80/20 rule": train on the top 20% highest-entropy tokens. TRL flag `top_entropy_quantile=0.2` (v0.20.0) — [TRL v0.20.0](https://github.com/huggingface/trl/releases/tag/v0.20.0); [TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index)
- An entropy bonus (`entropy_coef`) and adaptive entropy (`use_adaptive_entropy`, `entropy_target`, Skywork-OR1 style) were added to GRPOConfig in v1.8.0 — [TRL v1.8.0](https://github.com/huggingface/trl/releases/tag/v1.8.0). The docs warn that the default `entropy_target=0.2` "almost never triggers regularization" — [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

**Zero-advantage groups**
- A group whose rollouts all get the same reward has zero group-normalized advantage and gives no learning signal — [arXiv 2602.14338](https://arxiv.org/pdf/2602.14338)
- TRL logs `frac_reward_zero_std` (fraction of samples whose group has std 0) — [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- TRL states "Dynamic Sampling is not supported in TRL" for GRPOTrainer — [TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index). Zero-advantage group filtering exists only in **AsyncGRPOTrainer** (v1.17.0, 2026-10-29). It drops those groups but does not resample replacements — [TRL v1.17.0](https://github.com/huggingface/trl/releases/tag/v1.17.0); [TRL v1.18.0](https://github.com/huggingface/trl/releases/tag/v1.18.0)

### Inferences
- **Which matter for this task, ranked (my judgment):**
  1. **Signal density (zero-std groups).** With G=4 and per-prompt pass rate p, P(mixed group) = 1−p^G−(1−p)^G. At p=0.9: G=4 gives 0.34, G=8 gives 0.57, G=16 gives 0.82. At p=0.95: G=4 gives 0.19, G=16 gives 0.56 (my calculation; the formula is in [arXiv 2605.07114](https://arxiv.org/pdf/2605.07114)). Easy 2-digit ± questions probably sit near p≈1 for 0.5B-Instruct, so most starter batches give no gradient. Fix by raising G, offline difficulty filtering (pre-sample each train question at G=16, drop p∈{0,1} or downweight them), and oversampling medium and hard questions.
  2. **Loss normalization.** Under `loss_type="bnpo"/"dapo"`, tokens of zero-advantage samples still count in the denominator, which dilutes the effective step size. This is another reason to filter all-same groups offline (inference from the definitions in [grpo_config.py v0.22.0](https://github.com/huggingface/trl/blob/v0.22.0/trl/trainer/grpo_config.py)).
  3. **Std scaling.** The starter's 0.1 partial reward makes a group like {0.1, 0.1, 0.1, 0} look high-variance after std scaling. The model then gets a full-size update for *format*, not correctness, which is the Dr. GRPO difficulty bias. Use `scale_rewards="batch"` or `False`, or drop the 0.1 partial reward once format is learned.
  4. **KL=0.** It is safe with LoRA rank ≤2, since the adapter already limits drift. It saves compute.
  5. **Clip-higher and GSPO.** Inert at μ=1. They matter only if num_iterations>1 is used to squeeze more updates out of 1,800 prompts.
  6. **Overlong shaping and length bias** matter little at ≤128 tokens. Do **not** use `mask_truncated_completions=True`: inference truncates at 128, so a truncated completion is a real failure and should keep its negative signal.
- Entropy collapse is a real risk for a 0.5B model with greedy inference: a collapsed policy gives one deterministic answer. But greedy eval rewards a sharp mode. Monitor entropy, and add an entropy bonus only if `frac_reward_zero_std` climbs toward 1 early.

### Gaps
- No source found with a controlled ablation of DAPO, Dr. GRPO, or GSPO components on a ≤0.5B model. All component numbers come from 1.5B–32B models.
- I did not get the exact W-REINFORCE weighting value (λ) from the NSR paper; only the abstract was read.
- Clip-Cov/KL-Cov benchmark numbers and Lite PPO's full results were not extracted; only abstracts were read.

## Q2. Recommended G, temperature, KL beta, learning rate, and steps for small-model RLVR; larger G vs. more prompts

### Takeaway
Published small-model recipes cluster at **G=8–16, temperature 1.0, KL 0 to 1e-4, full-FT lr 1e-6** (≈1e-5 to 2e-5 for LoRA by the ~10× rule). On larger G vs. more prompts, the 2026 compute-allocation work says **few update steps → favor more prompts; more steps → favor more rollouts per prompt**. For this task, where many groups are all-correct, raise G to 8–16.

### Cited Findings
- **Group size**
  - DAPO G=16 — [DAPO](https://arxiv.org/html/2503.14476). Dr. GRPO G=8 — [Dr. GRPO](https://arxiv.org/html/2503.20783). SimpleRL-Zoo (incl. 0.5B) G=8, prompt batch 1,024 — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892). 0.5B technical study G=16 — [arXiv 2506.13404](https://arxiv.org/html/2506.13404v2)
  - NVIDIA NeMo-RL defaults to 8 generations per prompt and advises raising G when reward variance is low — [NeMo RLVR docs](https://docs.nvidia.com/nemotron/latest/train-models/reference/rl/rlvr.html)
  - IsoCompute Playbook (arXiv 2603.12151, 2026): the compute-optimal rollouts per problem rises with budget, then plateaus. More rollouts reduce cross-problem interference. Problems per batch mostly affects stability. Favor more problems when sequential steps are few, and more rollouts as steps grow — [arXiv 2603.12151](https://arxiv.org/html/2603.12151)
  - BroRL (arXiv 2510.01180): scaling rollouts per example into the hundreds or thousands removes apparent RLVR plateaus, while extra training steps alone show diminishing returns — [BroRL](https://arxiv.org/pdf/2510.01180v1)
  - 2-GRPO: G=2 keeps 97.6% of G=16 at about 21% of the time — [arXiv 2510.00977](https://arxiv.org/abs/2510.00977)
  - Adaptive allocation: P(≥1 correct) = 1−(1−p)^G saturates fast for easy prompts and stays small for hard ones — [arXiv 2605.07114](https://arxiv.org/pdf/2605.07114); variance-based per-prompt allocation (VIP) — [arXiv 2602.01601](https://arxiv.org/html/2602.01601v3)
- **Temperature**
  - On Qwen2.5-0.5B, SimpleRL-Zoo found training at temperature 1.0 and 1.2 beats 0.8 and 0.6. But models trained at high temperature need a higher eval temperature, because **greedy decoding tends to produce repetitive output** — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892)
  - Dr. GRPO uses 1.0, DAPO trains at 1.0, Lite PPO uses 0.99 with top_p 0.99 and top_k 100 — [Dr. GRPO](https://arxiv.org/html/2503.20783); [DAPO](https://arxiv.org/html/2503.14476); [TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index)
- **KL**: 0 (DAPO, Dr. GRPO, TRL default ≥v0.19); 1e-4 (SimpleRL-Zoo); 0.001 (DeepSeek-R1 / INTELLECT-2 / DeepSeek-V3.2 repros in TRL) — sources as in Q1 and [TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index)
- **Learning rate**
  - Full fine-tuning RL lr is 1e-6 in DAPO, Dr. GRPO, the 0.5B study, and the TRL default — [DAPO](https://arxiv.org/html/2503.14476); [Dr. GRPO](https://arxiv.org/html/2503.20783); [arXiv 2506.13404](https://arxiv.org/html/2506.13404v2)
  - Thinking Machines, "LoRA Without Regret" (2025): LoRA **matches full fine-tuning in policy-gradient RL even at rank 1**, because RL carries about O(1) bits per episode. The optimal LoRA LR is about 10× the full-FT LR (fitted 9.8×), possibly about 15× for short runs under 100 steps. **MLP-only LoRA beats attention-only in RL; MLP+attention ≈ MLP-only.** α=32 was used — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)
- **Steps and data**: DeepScaleR-style 1.5B RL reached AMC23 63→80% from about 7k samples in under 24h on 4×A40 (about $42). Instability appeared with prolonged training — [arXiv 2503.16219](https://arxiv.org/abs/2503.16219)
- **Qwen2.5-0.5B dimensions** (for the LoRA budget): hidden 896, intermediate 4864, 24 layers, 14 heads / 2 KV heads, tied embeddings — [config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)

### Inferences
- **LoRA budget math** (computed from config.json): parameters per unit of rank are 549,888 for all 7 linear projections, 414,720 for MLP-only (gate/up/down), and 135,168 for attention-only (q/k/v/o). Under the ≤1,000,000 cap, the options are **rank 1 on all linear layers (550k)**, **rank 2 on MLP-only (829k)**, or MLP r=2 + q,v r=1 (≈897k). Per LoRA Without Regret, rank 1–2 is enough for RL, and MLP placement matters more than attention.
- **Suggested starting config** (my synthesis, not from one source): G=8 (or 16 if memory allows) with fewer prompts per step; temperature 1.0; beta=0; LoRA lr ≈1e-5 to 2e-5 (the starter's 2e-5 is consistent with the ~10–15× rule for short runs), constant with short warmup; `max_completion_length=128` to match inference; `loss_type="dr_grpo"` or `"dapo"`; `scale_rewards="batch"` or `False`; 300–600 steps, choosing the checkpoint by greedy validation accuracy.
- Because inference is greedy, validate with greedy decoding during training. SimpleRL-Zoo's warning about repetition under greedy decoding after high-temperature training applies directly.
- With 1,800 questions and many all-correct easy items, **prompt curation is probably worth more than any loss variant**. Filter or downweight prompts with pass rate ≈1, and oversample hard (2-digit × 2-digit − 2-digit) ones.

### Gaps
- No controlled G-vs-prompts study for ≤0.5B models was found. The IsoCompute and BroRL findings come from larger models.
- No LoRA-specific RL learning-rate sweep on Qwen2.5-0.5B was found. The 10× rule comes from Llama-3.1-8B and Qwen3-8B.

## Q3. Which features are flags in TRL GRPOTrainer, and in which version were they added?

### Takeaway
The starter's **TRL 0.18.1 already has** `loss_type` (grpo/bnpo/dr_grpo; default bnpo), boolean `scale_rewards`, `epsilon_high`, `num_iterations`, `mask_truncated_completions`, and `vllm_mode` (colocate available). **Upgrade to ≥0.22** to get `loss_type="dapo"` and `scale_rewards="batch"`, and to ≥0.20 for `top_entropy_quantile` and `importance_sampling_level="sequence"` (GSPO). Dynamic sampling is **not** in the synchronous GRPOTrainer, even in the latest TRL (v1.19.0, 2026-11-25).

### Cited Findings
| Feature | Flag | Added in | Source |
|---|---|---|---|
| Multi-step reuse | `num_iterations` (μ) | v0.16.0 (2025-03-22) | [v0.16.0](https://github.com/huggingface/trl/releases/tag/v0.16.0) |
| Clip-higher | `epsilon_high` (e.g. 0.28) | v0.16.0 | [v0.16.0](https://github.com/huggingface/trl/releases/tag/v0.16.0) |
| Disable std scaling (Dr. GRPO) | `scale_rewards=False` (bool) | v0.16.0 | [v0.16.0](https://github.com/huggingface/trl/releases/tag/v0.16.0) |
| Skip ref model when beta=0 | `beta=0.0` | v0.16.0 | [v0.16.0](https://github.com/huggingface/trl/releases/tag/v0.16.0) |
| Loss types grpo/bnpo/dr_grpo | `loss_type` | v0.17.0 (2025-04-25) | [v0.17.0](https://github.com/huggingface/trl/releases/tag/v0.17.0) |
| Overlong filtering | `mask_truncated_completions=True` | v0.17.0 | [v0.17.0](https://github.com/huggingface/trl/releases/tag/v0.17.0) |
| vLLM colocate | `vllm_mode="colocate"` | present in v0.18.x (colocate fixes in v0.18.0 notes; field in v0.18.1 source, default "server") | [v0.18.0](https://github.com/huggingface/trl/releases/tag/v0.18.0); [grpo_config v0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_config.py) |
| beta default → 0.0 | default change | v0.19.0 (2025-06-21) | [v0.19.0](https://github.com/huggingface/trl/releases/tag/v0.19.0) |
| GSPO | `importance_sampling_level="sequence"` | v0.20.0 (2025-07-29) | [v0.20.0](https://github.com/huggingface/trl/releases/tag/v0.20.0) |
| High-entropy token training | `top_entropy_quantile=0.2` | v0.20.0 | [v0.20.0](https://github.com/huggingface/trl/releases/tag/v0.20.0) |
| DAPO token-level loss (new default) | `loss_type="dapo"` | v0.22.0 (2025-08-29) | [v0.22.0](https://github.com/huggingface/trl/releases/tag/v0.22.0) |
| Lite PPO batch std | `scale_rewards="batch"` (now str: group/batch/none) | v0.22.0 | [v0.22.0](https://github.com/huggingface/trl/releases/tag/v0.22.0) |
| CISPO loss | `loss_type="cispo"` | v0.26.0 (2025-12-09) | [v0.26.0](https://github.com/huggingface/trl/releases/tag/v0.26.0) |
| vllm_mode default → colocate | default change | v1.0.0 | [v1.0.0](https://github.com/huggingface/trl/releases/tag/v1.0.0) |
| Entropy bonus / adaptive entropy | `entropy_coef`, `use_adaptive_entropy`, `entropy_target` | v1.8.0 (2026-07) | [v1.8.0](https://github.com/huggingface/trl/releases/tag/v1.8.0) |
| Zero-advantage group filtering | automatic, **AsyncGRPOTrainer only** | v1.17.0 (2026-10-29) | [v1.17.0](https://github.com/huggingface/trl/releases/tag/v1.17.0) |

- Defaults at **v0.18.1** (read from source): num_generations 8, temperature 1.0, learning_rate 1e-6, **beta 0.04**, num_iterations 1, epsilon 0.2, epsilon_high None, scale_rewards True, **loss_type "bnpo"**, mask_truncated_completions False, vllm_mode "server" — [grpo_config.py v0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_config.py)
- v0.18.1 help text: `'grpo'` normalizes over sequence length and is "not recommended due to length bias". `'bnpo'` normalizes over active tokens in the **local** batch (equals GRPO when per_device_train_batch_size==1) — [grpo_config.py v0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_config.py)
- Defaults at **v0.22.0**: beta 0.0, loss_type "dapo" (normalizes by active tokens in the **global accumulated** batch), scale_rewards "group", top_entropy_quantile 1.0, importance_sampling_level "token" — [grpo_config.py v0.22.0](https://github.com/huggingface/trl/blob/v0.22.0/trl/trainer/grpo_config.py)
- A `scale_rewards` bug fix landed in v0.23.0 ("Fix scale_rewards issue in GRPO", PR #3992) — [v0.23.0](https://github.com/huggingface/trl/releases/tag/v0.23.0)
- Current docs list loss types dapo (default), dr_grpo, sapo, cispo, vespo (plus grpo/bnpo/luspo per the paper index). vLLM importance-sampling correction is on by default (`vllm_importance_sampling_mode="sequence_mask"`) — [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer); [TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index)
- With vLLM plus the IS correction, newer TRL (v1.17.0) raises an error when `top_p<1.0` or `min_p>0` is set without `top_k>0` — [v1.17.0](https://github.com/huggingface/trl/releases/tag/v1.17.0)

### Inferences
- The minimal change is to stay on 0.18.1 and set `loss_type="dr_grpo"`, `scale_rewards=False`, `beta=0.0`, and `num_generations=8`. That already covers Dr. GRPO.
- Upgrading to ≥0.23 (past the scale_rewards fix) gives `dapo` + `batch` (Lite PPO) and the entropy flags. Going to v1.x changes defaults (colocate, vLLM IS correction, top_k validation), so pin the version and re-check defaults after upgrading.
- Dynamic sampling in sync GRPOTrainer must be done by hand: pre-filter the dataset by measured pass rate, or write a custom sampler or callback that refreshes difficulty estimates.

### Gaps
- I did not pin the exact release in which `vllm_mode="colocate"` was first introduced (it is present in v0.18.x). The "No GPU left behind" colocate blog was added to the docs in v0.19.0.
- Not verified: whether `top_entropy_quantile` and `entropy_coef` work with PEFT/LoRA in the 0.2x series.

## Q4. Reported GRPO results on Qwen2.5-0.5B(-Instruct)

### Takeaway
Pure GRPO on **Qwen2.5-0.5B-Instruct** raises GSM8K by about **+8 to +10 points (≈40–45% → ≈50–54%)**. Instruct+RL beats Base+RL and beats SFT/KD→RL pipelines at this scale. Several hybrid pipelines collapsed. No peer-reviewed arithmetic-only or countdown numbers for 0.5B-Instruct were found.

### Cited Findings
- "A Technical Study into 0.5B Reasoning LMs" (arXiv 2506.13404, 2025). Qwen2.5-0.5B-Instruct before → after RL: GSM8K 45.5→54.0, MATH500 31.4→32.4, Minerva 6.3→8.5, AMC23 5.0→7.5, OlympiadBench 6.2→7.6. Base+RL: GSM8K 34.2, MATH500 23.6. Instruct+SFT+RL: GSM8K 45.5 (no gain). Base+SFT+RL and Instruct+KD+RL **collapsed**. Settings: lr 1e-6, G=16, max completion 2048, ±1 format and ±1 accuracy rewards. The paper concludes RL alone on Instruct is best. (Note: the paper's text and tables are internally inconsistent in places) — [arXiv 2506.13404](https://arxiv.org/html/2506.13404v2)
- SimpleRL-Zoo, Qwen2.5-0.5B **base** zero-RL: GSM8K 36.7→49.5, MATH500 15.8→34.4, 6-benchmark avg 12.1→20.9. G=8, KL 1e-4, temperature 1.0, MATH L1–4 (≈8K problems), simpler step-by-step prompt for 0.5B/1.5B because of weak instruction following. Caveat: baselines were greedy, trained models were evaluated at T=1.0, top-p 0.95 — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892)
- Community LoRA+GRPO runs on 0.5B-Instruct, GSM8K full test (single seed, lower quality):
  - 43.3→49.6%. Format compliance moved 7.4%→0.3% — [XXG666/grpo-reward-design](https://github.com/XXG666/grpo-reward-design)
  - 39.1→49.7%, with format rate 84.7→99.6% — [gian-g3dai/grpo-lab](https://github.com/gian-g3dai/grpo-lab)
  - SFT 42.15 → GRPO 43.59 (McNemar p≈0.10, not significant) — [HF model card](https://huggingface.co/bhatraasim/qwen2.5-0.5b-gsm8k-grpo)
  - verl accuracy-reward GRPO 34.7→52.2 by step 116 (test set also used as validation) — [HF liangyue36](https://huggingface.co/liangyue36/qwen2.5-0.5b-gsm8k-posttraining)
  - (Attribution of the individual numbers to the specific repos comes from a search-engine summary and was not checked line by line.)
- Related 1.5B evidence: DeepSeek-R1-Distill-Qwen-1.5B + GRPO on about 7k samples gave AMC23 63→80% and AIME24 46.7%, with instability under prolonged training — [arXiv 2503.16219](https://arxiv.org/abs/2503.16219). Oat-Zero-1.5B (Dr. GRPO) reached MATH500 74.2 — [Dr. GRPO](https://arxiv.org/html/2503.20783)

### Inferences
- Expect gains on this task from GRPO to come mostly from **format reliability (the "FINAL: <int>" line) plus moderate arithmetic accuracy gains**. A 0.5B model's multiplication accuracy on 2-digit × 2-digit is capacity-limited. RL sharpens existing ability (consistent with the NSR mechanism claim in [arXiv 2506.01347](https://arxiv.org/abs/2506.01347)) more than it teaches new arithmetic.
- The collapse of SFT/KD→RL pipelines at 0.5B argues for starting RL directly from Instruct, perhaps with a short format warm-up only if format compliance is low.

### Gaps
- No published GRPO numbers were found for Qwen2.5-0.5B(-Instruct) on pure integer arithmetic or Countdown with ≤128-token outputs. TinyZero-style countdown reports for 0.5B were not located in this pass.
- No multi-seed variance estimates exist for 0.5B GRPO. Single-run differences of ±3 points on GSM8K are within noise (see the McNemar note above).
