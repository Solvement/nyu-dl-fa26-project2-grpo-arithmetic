# Reward design, curriculum and data selection for GRPO on Qwen2.5-0.5B-Instruct (arithmetic, 1,800 prompts)

Scope note: Setting = Qwen2.5-0.5B-Instruct, LoRA ≤1M params, GRPO, 1,800 labeled arithmetic prompts (600 easy / 600 medium / 600 hard), greedy ≤128-token inference, answer on last line as `FINAL: <int>`. Most cited papers use larger models (1.5B–32B) and long CoT (3k–20k tokens). Transfer to 0.5B and 128 tokens is inference, marked as such. Some sources only had abstracts available; this is flagged per item. Research date: 2026-12-03.

## Q1. Partial-credit / dense rewards for numeric answers (digit-wise, relative error, process rewards)

### Takeaway
Dense rewards give gradient signal when binary reward is all-0, but every 2025–26 source that tests them reports a hacking surface: verbosity (process rewards), loose matching, or approximate answers. The safe pattern is "outcome reward dominates; dense term is small, gated, or normalized only among correct responses."

### Cited Findings
- A continuous reward was used for clean synthetic arithmetic (RandomCalculation): r = 1 − 0.5·min(|a−b|, 1) − 0.5·min(|a−b|/(|b|+ε), 1), ε = 1e-6. It penalizes absolute and relative error. — [Wu et al., "Reasoning or Memorization", arXiv 2507.10532](https://arxiv.org/html/2507.10532v3)
- On RandomCalculation (integers 0–100, 1–20 steps of + − × ÷; RL used 700 train / 300 val problems per 5-step and 10-step subset), only the correct reward improved Qwen2.5-Math-7B beyond its Max@16 ceiling. Random and majority-incorrect rewards were unstable (marginal gain at 5 steps, none at 10 steps). Inverted reward collapsed performance. — [arXiv 2507.10532](https://arxiv.org/html/2507.10532v3)
- Llama3.1-8B-Instruct did not exceed Max@16 even with the correct reward on RandomCalculation. — [arXiv 2507.10532](https://arxiv.org/html/2507.10532v3)
- Directly adding a rubric-based PRM score to GRPO rewards caused reward hacking: "models exploit verbosity to inflate scores while accuracy collapses." Fix (PAPO): advantage = outcome component normalized over all responses + process component normalized only among correct responses. OlympiadBench 51.3% vs 46.3% for outcome-only; keeps improving after outcome-only plateaus. (March 2026 preprint.) — [Tan et al., PAPO, arXiv 2603.26535](https://arxiv.org/abs/2603.26535)
- PRM-induced hacking modes reported: "only thinking, not solving", and collapsing to 1 or 0 steps. Using min-form credit assignment (min over step rewards instead of sum) and mixing in ~10% verifiable rewards alleviates it. — [Cheng et al., "Stop Summation: Min-Form Credit Assignment", arXiv 2504.15275](https://arxiv.org/html/2504.15275v3)
- Search results (snippet-level only, not full-read) report: (a) GRPO trained against an imperfect verifier raised acceptance from 69.5% to 99.4% while true correctness fell from 30.5% to 2.2% — [Verifier Errors in RLVR, arXiv 2609.35677](https://arxiv.org/pdf/2609.35677); (b) rubric-style intermediate rewards help ordering "bad / partial / nearly complete" answers early in training — [Rubric-Grounded RL, arXiv 2605.08061](https://arxiv.org/pdf/2605.08061). Treat both as unverified preprint claims.
- Small-group noise matters for any reward shape: with G = 2 or 4, mean-baseline noise causes "advantage sign flips." MC-GRPO replaces the mean with a median baseline (G+1 rollouts, median gets zero advantage) and closes the G=2 vs G=8 gap to within 1%. (Jan 2026 preprint; abstract only read.) — [Kim, MC-GRPO, arXiv 2601.22582](https://arxiv.org/abs/2601.22582)

### Inferences
- For this task, exact integer match is what test accuracy measures. A relative-error term rewards "close" answers, so it can teach approximation. Keep any partial credit ≤ ~0.2–0.3 and strictly below the correct reward, and anneal it to 0 in the second half of training.
- A cheap, hard-to-hack dense signal here: Python-check each intermediate `x op y = z` equation in the output. To avoid the PAPO/PURE verbosity failure: (1) use the fraction or min of checked steps, not a sum; (2) apply it only when the final answer is correct (PAPO-style gating) or with a small weight; (3) cap the number of counted equations (e.g. ≤3, matching the task's ≤2 operations).
- Digit-wise match is a weaker analog of relative error with the same risk; no 2025–26 source evaluating it for RLVR was found.
- Because the task is clean synthetic arithmetic (like RandomCalculation), the correct-answer signal should carry real learning. Spurious-reward gains are less likely to dominate than on contaminated MATH benchmarks.

### Gaps
- No 2025–26 paper found that directly compares binary vs digit-wise vs relative-error reward on small-model arithmetic test accuracy.
- RandomCalculation paper reports results as curves; no exact numbers for the continuous reward vs binary were found in the text read.
- MC-GRPO model sizes and benchmark numbers were not on the abstract page.

## Q2. Format rewards, length penalties, overlong shaping for small models

### Takeaway
A rigid format reward can hurt exploration (SimpleRL-Zoo uses correctness only). Length handling should match the inference budget: DAPO's soft overlong punishment and token-level loss are the standard recipe; Dr. GRPO shows vanilla GRPO normalization inflates length of incorrect responses.

### Cited Findings
- SimpleRL-Zoo (10 base models including Qwen2.5-0.5B): a rigid format reward (e.g. penalizing non-boxed answers) hurt exploration; Llama-3.1-8B lengthened responses then collapsed; Qwen-2.5-7B lost accuracy and shortened CoT late. Default recipe = correctness only (+1/0). — [Zeng et al., SimpleRL-Zoo, arXiv 2503.18892](https://arxiv.org/html/2503.18892v3)
- SimpleRL-Zoo Qwen2.5-0.5B zero-RL results: GSM8K 36.7→49.5, MATH500 15.8→34.4, average of 6 benchmarks 12.1→20.9 (trained on MATH levels 1–4, ~8k problems). — [arXiv 2503.18892](https://arxiv.org/html/2503.18892v3)
- SimpleRL-Zoo hyperparameters: GRPO via verl, 8 rollouts/prompt, temperature 1.0, clip 0.2, KL loss coef 1e-4 (≤14B), ~100 iterations. Temperature ablation on Qwen2.5-0.5B: 1.0 or 1.2 beat 0.8 or 0.6. — [arXiv 2503.18892](https://arxiv.org/html/2503.18892v3)
- SimpleRL-Zoo warns that rising response length alone is not a sign of better reasoning (Mistral-7B produced incoherent mixed-language output). — [arXiv 2503.18892](https://arxiv.org/html/2503.18892v3)
- DAPO soft overlong punishment: R_length = 0 if |y| ≤ L_max − L_cache; ((L_max − L_cache) − |y|)/L_cache in the buffer zone; −1 if |y| > L_max. Added to correctness reward. Used L_max = 16,384, L_cache = 4,096. Ablation on Qwen2.5-32B AIME24: overlong filtering 30→36, soft overlong punishment 38→41. — [Yu et al., DAPO, arXiv 2503.14476](https://arxiv.org/html/2503.14476)
- DAPO token-level loss (normalize by total tokens across the group instead of per-sample mean): 41→42 on AIME24, mainly stability and healthier length growth. — [arXiv 2503.14476](https://arxiv.org/html/2503.14476)
- Dr. GRPO: GRPO has an optimization bias that artificially increases response length, especially for incorrect outputs; Dr. GRPO removes it and improves token efficiency at equal accuracy. Also: Qwen2.5 base models show strong reasoning even without templates, suggesting pretraining bias. (Abstract only read.) — [Liu et al., Dr. GRPO, arXiv 2503.20783](https://arxiv.org/abs/2503.20783)
- In 1-shot RLVR on Qwen2.5-Math-1.5B, a format-only reward (reward 1 if the answer is parseable) already lifts MATH500 to 65.0; the 1-example correctness run reaches 73.6, i.e. +8.6 beyond format. Large part of RLVR gains on small models can be format fixing. — [Wang et al., 1-shot RLVR, arXiv 2504.20571](https://arxiv.org/html/2504.20571)

### Inferences
- Inference uses greedy decoding with a 128-token cap. Train with the same cap (max_new_tokens = 128) so truncated outputs naturally get reward 0 (no FINAL line). Optionally add a DAPO-style soft penalty scaled down, e.g. L_max = 128, L_cache = 32 (penalty ramps from 96 to 128 tokens). This directly targets a failure mode that costs test points.
- Keep the starter 0.1 format credit only for the first phase (until format compliance ≈ 100% on a held-out set), then drop it or lower it to ~0.05. Measure a "format-only" baseline first: if Qwen2.5-0.5B-Instruct already formats well, most early gains are format, not arithmetic.
- Use token-level / Dr. GRPO-style loss normalization so wrong answers are not pushed longer.

### Gaps
- No source found that tests overlong shaping at a 128-token budget or on a 0.5B Instruct model.
- Not verified here which `loss_type` options the installed TRL version exposes (e.g. "dr_grpo", "dapo"); check the TRL GRPOConfig docs for the version in use.

## Q3. Curriculum and adaptive difficulty sampling

### Takeaway
Filtering out zero-variance groups (all-correct / all-wrong) is the single largest reported win in DAPO (+8 AIME). Targeting pass rate ≈ 0.5 (band 0.25–0.75) and adaptive curricula (AdaRFT) give smaller but consistent gains plus faster training. Easy-heavy data helps less.

### Cited Findings
- DAPO dynamic sampling: keep only groups with 0 < #correct < G; over-sample until the batch is full. Ablation: 42→50 AIME24 avg@32 (largest single gain). DAPO uses G = 16, no KL term, Clip-Higher ε_low = 0.2 / ε_high = 0.28 (+2). — [arXiv 2503.14476](https://arxiv.org/html/2503.14476)
- Online difficulty filtering: sample G rollouts, keep prompts with pass rate in a band such as 0.25–0.75; argued via reward variance ≈ learning signal, KL-bound maximized near p = 0.5. Reported ~+10 AIME and ~+4 average over plain GRPO across 5 math benchmarks, and comparable performance with < half the gradient updates. (EACL 2026.) — [Bae et al., arXiv 2504.03380](https://arxiv.org/html/2504.03380v2); [ACL Anthology](https://aclanthology.org/2026.eacl-long.30)
- AdaRFT: precompute difficulty d = 100(1 − s/n) from n rollouts; each step pick problems closest to target T; update T' = clip(T + η·tanh(α·(R_avg − β)), d_min, d_max), β = 0.5, η = 50, α = 2, T₀ = 0. β = 0.2 and 0.8 were worse. — [Shi et al., AdaRFT, arXiv 2504.05520](https://arxiv.org/html/2504.05520)
- AdaRFT results (single seed): Qwen2.5-Math-1.5B uniform data 41.11% vs PPO 37.20%; skew-difficult 40.48% vs 37.41%; skew-easy 39.18% vs 38.46%. PPO needed ~72% more steps to match on skew-difficult 1.5B. "Up to 2×" time saving excludes the upfront difficulty estimation cost. Smallest model tested: 1.5B. — [arXiv 2504.05520](https://arxiv.org/html/2504.05520)
- Learnability (high success-variance, i.e. p(1−p)-style) prioritization: with PPO and VinePPO, many questions are solved by all or no attempts; prioritizing mixed-outcome questions "consistently boosts training performance" (abstract only read; no numbers). — [Foster et al., arXiv 2502.12272](https://arxiv.org/abs/2502.12272)
- A cross-domain RLVR study uses the gap between strong-model and weak-model pass rates as a learnability proxy and drops samples a strong model always fails (often mislabeled/ambiguous). — [Cheng et al., arXiv 2506.14965](https://arxiv.org/pdf/2506.14965) (search snippet)
- SimpleRL-Zoo: difficulty must match the model. Mistral-7B got worse as data got harder; Qwen-2.5-7B got worse with easier data. — [arXiv 2503.18892](https://arxiv.org/html/2503.18892v3)
- SimpleRL-Zoo sampling-size ablation (Mistral-24B): N = 32 beat N = 8 by ~6 points at 100 steps; N = 1 or 4 was unstable. — [arXiv 2503.18892](https://arxiv.org/html/2503.18892v3)

### Inferences
- Concrete plan for 1,800 prompts:
  1. Before training, run the base model with 16 samples per prompt at temperature 1.0 (1,800 × 16 ≤128-token generations, cheap). Record pass rate p per prompt. Also record greedy correctness (the metric that matters).
  2. Raise G from 4 to 8 (16 if memory allows). With G = 4 and p ≈ 0.9 on easy items, P(all 4 correct) ≈ 0.66, so most easy groups give zero gradient.
  3. Sample prompts weighted by p(1−p) (or keep band 0.1–0.9), recompute p online from each epoch's rollouts. Keep a small share (~10%) of solved easy prompts as anti-forgetting replay.
  4. Filter zero-variance groups at batch time (DAPO). If the framework cannot over-sample, at least drop them from the loss so they do not dilute the batch mean.
- Easy→hard ordering by the given labels (easy/medium/hard) is a cheap default, but pass-rate-based selection is better grounded: the labels may not match what the 0.5B model finds hard.
- Use temperature ~1.0 for rollouts (SimpleRL-Zoo 0.5B ablation), while evaluating greedy.

### Gaps
- No curriculum paper tested Qwen2.5-0.5B-Instruct or short-answer arithmetic. AdaRFT's smallest is 1.5B; Bae et al. model sizes not read in full.
- No source compares fixed easy→medium→hard ordering against pass-rate sampling on the same small arithmetic data.

## Q4. Data efficiency: 1-shot / few-shot RLVR, repeated epochs, how many passes over 1,800 prompts

### Takeaway
RLVR tolerates massive repetition: 1 example repeated for ~1,500 steps still improved test accuracy ("post-saturation generalization"), with overfitting only after ~1,400–1,800 steps. But the 1.2k-example run degraded on test before training accuracy converged, so a held-out validation split and early stopping are needed at our data scale.

### Cited Findings
- 1-shot RLVR (Qwen2.5-Math-1.5B): MATH500 36.0→73.6 with one example; 2 examples → 74.8, slightly above the 1.2k DeepScaleR subset (73.6). Works with GRPO and PPO. — [Wang et al., arXiv 2504.20571](https://arxiv.org/abs/2504.20571)
- Setup: verl, batch 128, 8 responses/prompt, single example duplicated to fill the batch, temp 0.6, KL 0.001, entropy coefficient −0.001 (i.e. entropy bonus). — [arXiv 2504.20571](https://arxiv.org/html/2504.20571)
- Post-saturation generalization: training accuracy saturates before step 100, yet π1 gains +3.4% avg from step 100 to 1,540, π13 gains +9.9% from step 500 to 2,000. Not seen with the 1.2k DSR-sub run, where test performance drops before training accuracy converges. — [arXiv 2504.20571](https://arxiv.org/html/2504.20571)
- Overfitting signs appear after ~1,400 (π1) / ~1,800 (π13) steps: training outputs mix correct steps with meaningless multilingual text; test outputs stay normal for a while. — [arXiv 2504.20571](https://arxiv.org/html/2504.20571)
- Example selection: rank examples by variance of their per-epoch training-accuracy history (computed from a 500-step run on 1,209 examples). Beats random selection on Qwen2.5-Math-7B, but authors say it is not necessarily optimal. Some examples improve mainly via format fixing. — [arXiv 2504.20571](https://arxiv.org/html/2504.20571)
- Full-set comparison: DSR-sub 1,209 examples MATH500 75.2 vs π1 74.0 vs π13 74.4. — [arXiv 2504.20571](https://arxiv.org/html/2504.20571)
- Prolonged GRPO on a 1.5B model (7k samples, 4×A40, < 24h, $42) brought optimization instability and length-constraint problems. (Abstract only.) — [Dang & Ngo, "RL for Reasoning in Small LLMs: What Works and What Doesn't", arXiv 2503.16219](https://arxiv.org/abs/2503.16219)

### Inferences
- 1,800 prompts is not a data bottleneck for RLVR; it is enough for many epochs. A sensible budget: 3–10 passes, i.e. with batch 64 prompts × G = 8, ~85–280 optimizer steps; stop on a held-out validation set (take ~150–200 prompts stratified by difficulty, greedy decoding, 128 tokens — the test protocol).
- Because 1-shot gains are mostly on a math-pretrained model, do not expect the same multiplier for 0.5B-Instruct on arithmetic. The usable lesson is "repetition is not harmful by itself; watch validation, not training reward."
- The variance-of-history signal from 1-shot RLVR and p(1−p) from Q3 point the same way: prompts whose correctness flips across epochs are the most valuable.

### Gaps
- No source reports a recommended number of epochs for a ~2k-prompt dataset on a 0.5B model.
- 1-shot RLVR Appendix results for Qwen2.5-1.5B (non-Math) and instruct models were not read.

## Q5. Warnings: spurious rewards on Qwen2.5, entropy collapse, overfitting with small data

### Takeaway
Qwen2.5 (esp. Math) can gain from random rewards via a GRPO clipping bias; this effect fades on clean arithmetic. Entropy collapses early and caps performance; small entropy bonus, temperature 1.0 and Clip-Higher counter it. Run a random-reward control and a format-only control to know what your reward actually adds.

### Cited Findings
- Spurious rewards: random reward improved Qwen2.5-Math-7B MATH500 by +21.4 points vs +29.1 for ground-truth reward. Code-style reasoning frequency rose 65% → 90%+. Gains often fail on Llama3 and OLMo2; effect "highly model-dependent." Cause: clipping bias in GRPO amplifies pretraining-preferred behaviors. Recommendation: validate across model families. — [Shao et al., Spurious Rewards, arXiv 2506.10947](https://arxiv.org/abs/2506.10947)
- Qwen2.5 contamination: gains on MATH-500/AMC/AIME may reflect memorization; on clean RandomCalculation only accurate rewards give steady improvement. — [arXiv 2507.10532](https://arxiv.org/html/2507.10532v3)
- Entropy collapse: entropy drops sharply early; empirical law R = −a·e^H + b, so performance ceiling at H = 0 is −a + b. Cause: covariance between action log-prob and advantage stays positive. Fixes: Clip-Cov and KL-Cov (restrict updates on high-covariance tokens). (Abstract only.) — [Cui et al., arXiv 2505.22617](https://arxiv.org/abs/2505.22617)
- Entropy bonus in 1-shot RLVR: with entropy loss MATH500 74.8 vs 70.8 without; too large (−0.003) destabilizes (73.6). Without entropy, improvement stalls after ~150 steps; temperature 1.0 adds ~+0.8%. — [arXiv 2504.20571](https://arxiv.org/html/2504.20571)
- Entropy-only (no reward) training for 20 steps raised Qwen2.5-Math-1.5B MATH500 to 63.4 — close to format-reward's 65.0 — gains fade later. Shows small models can improve from "free" signals unrelated to correctness. — [arXiv 2504.20571](https://arxiv.org/html/2504.20571)
- DAPO Clip-Higher (ε_high 0.28) is explicitly an anti-entropy-collapse device (+2 AIME). — [arXiv 2503.14476](https://arxiv.org/html/2503.14476)
- Overfitting with ~1.2k examples: test performance drops before training accuracy converges. — [arXiv 2504.20571](https://arxiv.org/html/2504.20571)
- SFT before RL can limit exploration: >20 general-SFT steps substantially reduced RL potential in SimpleRL-Zoo. — [arXiv 2503.18892](https://arxiv.org/html/2503.18892v3)

### Inferences
- Run two cheap controls on the same budget: (a) format-only reward, (b) random reward. If the main run does not beat both on the validation split, the reward is not teaching arithmetic.
- Monitor per-step policy entropy and group reward std. Entropy falling toward 0 with flat validation → raise temperature, add a small entropy bonus (~0.001), or use Clip-Higher (ε_high ≈ 0.28).
- Greedy inference makes entropy collapse partly harmless at test time, but it still kills exploration during training (all-same groups → zero gradient), which compounds the G = 4 problem.
- LoRA ≤1M params already restricts drift; KL penalty can likely be small or zero (DAPO drops it; SimpleRL-Zoo uses 1e-4), but this is untested at 0.5B LoRA.

### Gaps
- No source quantifies spurious-reward effects on Qwen2.5-0.5B-Instruct specifically.
- Entropy-mechanism paper's model sizes and gains were not in the abstract read.
- No source found on LoRA rank / parameter-budget interaction with entropy collapse in GRPO.
