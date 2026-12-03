# LoRA / PEFT Adapter Design for GRPO on Qwen2.5-0.5B-Instruct (≤1M trainable params)

Scope: which modules, rank, alpha, LoRA variant, and LR for RLVR/GRPO under a 1,000,000-param cap; exact param table for Qwen2.5-0.5B; SFT→GRPO adapter continuation. Research date: 2026-12-03.

## Q1. What does "LoRA Without Regret" (Thinking Machines, 2025) find for RL, and what other 2025–26 work says about tiny adapters for RL?

### Takeaway
For policy-gradient RL, LoRA matches full fine-tuning even at rank 1, provided it is applied to all layers (MLP matters most; attention-only underperforms) and LR is ~10x the full-FT LR. Follow-up work (TinyLoRA, 2026) shows GRPO can reach large GSM8K gains with 13–200 parameters on 3B–7B Qwen models, but "low-parameter adaptation works better with larger models", so a 0.5B model likely needs more of its budget; one 2025 RLVR PEFT benchmark found rank 1 weaker than rank 16.

### Cited Findings
**LoRA Without Regret (Schulman et al., Thinking Machines, Sep 2025)**
- "LoRA fully matches the learning performance of FullFT" for policy-gradient RL "even with ranks as low as 1." — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)
- Reason (info-theoretic): SFT gives O(#tokens) bits per episode; policy-gradient RL gives O(1) bits per episode (advantage entropy ≲ log B). "RL absorbs ~1000 times less information per token." — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)
- "Attention-only LoRA underperforms MLP-only LoRA"; MLP-only ≈ MLP+attention; attention adds nothing on top of MLP. Recommendation: apply to all layers, especially MLP/MoE. — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)
- Optimal LoRA LR is "consistently 10x" the full-FT LR, for SFT and RL (fitted multiplier 9.8 from a sweep over 14 Llama/Qwen models); for very short runs (<~100 steps) anecdotal ~15x. RL shows "a wider range of performant learning rates." — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)
- Parametrization: standard PEFT init (A uniform ~1/√d_in, B = 0), alpha = 32 fixed across ranks; the 1/r factor "makes the optimal learning rate approximately independent of rank" (changes <2x between r=4 and r=512 in SFT). "We were unable to improve on these hyperparameters." — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)
- Batch size: LoRA is less tolerant of large batches than full FT; the gap grows with batch size independent of rank. This was measured in SFT, not RL. — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)
- RL setup: GRPO-like group-mean baseline, importance-sampling correction, constant LR, no warmup. Models: Llama-3.1-8B on MATH/GSM8K (Qwen2.5 avoided because of math-heavy pretraining); Qwen3-8B-Base on DeepMath. — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)

**TinyLoRA — "Learning to Reason in 13 Parameters" (Morris et al., FAIR/Cornell/CMU, Feb 2026)**
- Parametrization builds on LoRA-XS: W' = W + UΣ(Σᵢ vᵢPᵢ)Vᵀ, with U,Σ,V from truncated SVD of frozen W, Pᵢ fixed random r×r, only vector v trained; v can be tied across modules down to 1 parameter. Applied to q,k,v,o,gate,up,down. Frozen rank r=2 best ("larger values degrade"). — [arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)
- Qwen2.5-7B-Instruct GRPO GSM8K: base 88.2 → 91.8 (13 params), 92.2 (196), 92.8 (100,352), full FT 91.7. MATH500: 64.6 → 74.6 (13), 78.0 (6,272), full FT 78.2. — [arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)
- Qwen2.5-3B-Instruct GSM8K: base 76.0 → 80.9 (16 params), 85.3 (63), 85.4 (252), full FT 87.0. — [arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)
- RL vs SFT at tiny budgets: RL 91%/95% at 13/120 params vs SFT 83%/84%; SFT needs roughly ≥1M params to work well (Fig. 2 caption). — [arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)
- "Low-parameter adaptation works better with larger models"; Qwen needs ~10x fewer params than LLaMA. No Qwen2.5-0.5B results. LR swept {1e-7 … 2e-4} per budget; chosen LRs not reported. GSM8K GRPO: no KL, 3 epochs, exact-match reward. — [arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)
- Unofficial implementation: [github.com/ANRGUSC/TinyLoRA](https://github.com/ANRGUSC/TinyLoRA)

**RL finetunes small subnetworks (Mukherjee et al., UIUC, NeurIPS 2025)**
- RL updates only ~5–30% of parameters; the rest stay nearly unchanged. Subnetworks overlap across seeds, datasets and RL algorithms. The sparse updates are nearly full-rank per matrix, and nearly all matrices get similarly sparse updates (not layer-localized). Main cause: training on near-on-policy data; KL/clipping matter little. — [arXiv 2505.11711](https://arxiv.org/abs/2505.11711); [NeurIPS poster](https://neurips.cc/virtual/2025/poster/120324)

**"The Path Not Taken: RLVR Provably Learns Off the Principals" (Zhu et al., Nov 2025)**
- RLVR updates low-magnitude, off-principal weight directions; SFT targets principal weights and distorts the spectrum. Principal-targeted PiSSA gave no clear gain over LoRA (third-party summaries report instability). — [arXiv 2511.08567](https://www.arxiv.org/pdf/2511.08567); [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/155162). Note: details partly from abstract/secondary summaries.

**Tina: Tiny Reasoning Models via LoRA (Apr 2025, ICLR 2026)**
- DeepSeek-R1-Distill-Qwen-1.5B, GRPO, LoRA r=32, alpha=128, dropout 0.05, LR 1e-6 cosine, warmup 0.1, group size 4, batch 32. Rank ablation (avg score): r4 47.72, r8 47.89, r16 48.92, r32 48.47, r64 46.95 — flat across 4–32. LR ablation: 5e-6 47.87, 1e-6 48.47, 5e-7 47.91 ("not drastic"). Hypothesis: LoRA-RL mainly learns format/structure while keeping knowledge. — [arXiv 2504.15777](https://arxiv.org/html/2504.15777v1)

**Adaptive rank allocation fails under GRPO (Sawant, May 2026, EMNLP 2026 Insights workshop)**
- Qwen2.5-1.5B, GRPO, GSM8K: gradient-importance-proportional rank allocation 70.0% vs uniform 74.5% at equal budget. GRPO gradient importance across layers is flat (max/min 2.17x). Single seed. — [arXiv 2605.07366](https://arxiv.org/abs/2605.07366)

**Parameter placement in LoRA (Sehanobish & Lovering, May 2026)**
- With A frozen and only k entries of B trained: random placement fails under GRPO; gradient-informed placement recovers LoRA accuracy. Selected parameters concentrate in residual-stream-writing projections (V, O, Down). GRPO gradients are high-rank and nearly orthogonal across steps. Models 1.5B–8B. — [arXiv 2605.12207](https://arxiv.org/abs/2605.12207)

### Inferences
- Under a 1M cap, capacity is not the bottleneck for RL itself: rank-1 all-linear (549,888) already exceeds the information the 1,800-question GRPO run can transfer. The cap matters more for any SFT warm start.
- The starter config (q,v only) is the configuration LoRA Without Regret warns against: no MLP coverage. The highest-value change is to cover MLP (and o/down, which write to the residual stream).
- Uniform rank across layers is the safe default for GRPO (2605.07366); do not use AdaLoRA-style importance allocation.
- 0.5B is far smaller than all tested models; "smaller model needs more params" (TinyLoRA) argues for spending most of the 1M budget, not for going ultra-tiny.

### Gaps
- No primary source tests LoRA-RL on Qwen2.5-0.5B specifically.
- LoRA Without Regret's batch-size finding is SFT-only; no RL batch-size result found.
- The absolute optimal RL LR values from LoRA Without Regret figures were not extracted.

## Q2. Which LoRA variants help under a fixed budget (rsLoRA, DoRA, PiSSA, LoRA+, VeRA, LoRA-XS), especially for RL/reasoning?

### Takeaway
The only RLVR-specific benchmark (2512.23165, ICML 2026) ranks DoRA best (beats LoRA and full FT on 1.5B), LoRA+ robust, rsLoRA ≈ LoRA; PiSSA/MiLoRA collapse; IA3 fails; VeRA/rank-1 barely move off baseline. Avoid SVD-principal inits for RL. DoRA costs extra magnitude params (d_out per module), which must be counted against the 1M cap.

### Cited Findings
- "Evaluating Parameter Efficient Methods for RLVR" (Dec 2025; ICML 2026): DeepSeek-R1-Distill-Qwen-1.5B, GRPO/DAPO/Dr.GRPO, all linear modules, r=32, alpha=64, dropout 0.05, constant LR 1e-5, no warmup. Avg accuracy: base 40.5, full FT 44.9, LoRA 42.5, **DoRA 46.6**, AdaLoRA 44.2, MiSS 43.4, LoRA-FA 43.0, **LoRA+ 43.9**, rsLoRA 42.3, VeRA 40.7, LN-tuning 41.8, IA3 22.3, MiLoRA 18.0, **PiSSA 0.2**. — [arXiv 2512.23165](https://arxiv.org/html/2512.23165v2); [ICML poster](https://icml.cc/virtual/2026/poster/66095)
- Same paper, LoRA rank ablation: r1 40.5, r8 42.3, r16 43.9, r32 42.5; advises "avoiding extreme rank reduction." Note r1 = base (40.5) here, which conflicts with LoRA Without Regret's rank-1 sufficiency (different model, LR not retuned per rank, alpha=64 scale). — [arXiv 2512.23165](https://arxiv.org/html/2512.23165v2); contrast [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Same paper: PiSSA collapse explained by RLVR updates living in low-curvature, non-principal subspaces (citing Zhu et al. 2025); LR "as critical as the choice of the PEFT method itself." 7B scaling: LoRA 54.8, DoRA 55.0, LoRA+ ~55.0–55.5 (gap shrinks at 7B). — [arXiv 2512.23165](https://arxiv.org/html/2512.23165v2)
- PEFT semantics: default scale = lora_alpha/r; `use_rslora=True` → lora_alpha/√r. `use_dora=True` decomposes into magnitude + direction; "can improve the performance of LoRA especially at low ranks"; bigger overhead than LoRA, merge for inference. LoRA+ via `peft.optimizers.create_loraplus_optimizer(..., loraplus_lr_ratio=16)` (B gets ratio× LR). `target_modules="all-linear"` excludes the output layer. PiSSA via `init_lora_weights="pissa"`. — [HF PEFT LoRA guide](https://huggingface.co/docs/peft/main/en/developer_guides/lora)
- GeoRA (geometry-aware LoRA for RLVR, Jan 2026) exists as an RLVR-specific variant; not examined. — [arXiv 2601.09361](https://arxiv.org/html/2601.09361v1)

### Inferences
- Ranking for this project: DoRA (if budget allows) ≥ LoRA+ ≥ plain LoRA ≈ rsLoRA ≫ PiSSA/MiLoRA/IA3. DoRA + all-linear r=1 = 854,016 params (fits).
- rsLoRA only changes the scale (alpha/√r vs alpha/r). At r ≤ 4 it is equivalent to retuning alpha/LR; low value here.
- LoRA-XS/TinyLoRA are the right tools only if the goal is minimum params; with 1M allowed, they waste budget. LoRA-XS r=64 on all 168 linear modules = 688,128 params (r² per module), r=77 = 996,072 — an option but needs custom code (TinyLoRA repo) and has no 0.5B evidence.
- DoRA's training speed overhead matters for a Kaggle GPU budget with vLLM-free generation; merge before eval.

### Gaps
- No RL evidence for LoRA-XS at moderate r or for VeRA beyond the 1.5B benchmark.
- No source tests DoRA vs LoRA on a model as small as 0.5B.
- Recommended loraplus_lr_ratio for RL not stated (PEFT example uses 16; original LoRA+ paper, 2024, not re-checked).

## Q3. Exact trainable-param counts on Qwen2.5-0.5B and which fit ≤1M

### Takeaway
Verified dims: 24 layers, hidden 896, intermediate 4864, 14 Q heads / 2 KV heads (head dim 64 → k/v out = 128), tied embeddings. Per layer, LoRA params = r × 22,912 for all 7 linear modules. Fits ≤1M: all-linear r=1 (549,888), DoRA all-linear r=1 (854,016), MLP-only r=2 (829,440), MLP r=2 + attention r=1 (964,608), qkvo r=7 (946,176), q,v r=14 (946,176). All-linear r=2 (1,099,776) does NOT fit.

### Cited Findings
- Config: num_hidden_layers 24, hidden_size 896, intermediate_size 4864, num_attention_heads 14, num_key_value_heads 2, tie_word_embeddings true, vocab 151,936. — [HF config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)
- LoRA on a d_in→d_out linear adds r·(d_in + d_out) params (A: r×d_in, B: d_out×r); scale alpha/r. — [HF PEFT LoRA guide](https://huggingface.co/docs/peft/main/en/developer_guides/lora)

Per-module LoRA cost per layer (r=1): q 896→896 = 1,792; k 896→128 = 1,024; v 896→128 = 1,024; o 896→896 = 1,792; gate 896→4864 = 5,760; up 896→4864 = 5,760; down 4864→896 = 5,760. Sum = 22,912. DoRA magnitude vector adds d_out per module (all 7: 12,672 per layer).

Computed table (×24 layers; bias="none"; checked by script; starter q,v r=8 = 540,672 matches the task statement):

| Target modules | r=1 | r=2 | r=3 | r=4 | r=7 | r=8 | r=14 | Max r ≤1M | DoRA extra |
|---|---|---|---|---|---|---|---|---|---|
| all 7 (q,k,v,o,gate,up,down) | **549,888** | 1,099,776 ✗ | — | — | — | — | — | 1 | 304,128 |
| MLP only (gate,up,down) | 414,720 | **829,440** | 1,244,160 ✗ | — | — | — | — | 2 | 254,976 |
| attention q,k,v,o | 135,168 | 270,336 | 405,504 | 540,672 | **946,176** | 1,081,344 ✗ | — | 7 | 49,152 |
| q,v (starter) | 67,584 | 135,168 | 202,752 | 270,336 | 473,088 | 540,672 | **946,176** | 14 | 24,576 |
| v,o,down (residual writers) | 205,824 | 411,648 | 617,472 | **823,296** | — | — | — | 4 | 46,080 |
| up,down | 276,480 | 552,960 | **829,440** | 1,105,920 ✗ | — | — | — | 3 | 138,240 |

Mixed / variant configs (via PEFT `rank_pattern` or `use_dora`):

| Config | Params | Fits |
|---|---|---|
| all-linear r=1 + DoRA | 854,016 | yes |
| MLP r=2 + attn (qkvo) r=1 | 964,608 | yes |
| attn (qkvo) r=4 + MLP r=1 | 955,392 | yes |
| MLP r=1 + DoRA | 669,696 | yes |
| MLP r=2 + DoRA | 1,084,416 | no |
| qkvo r=7 + DoRA | 995,328 | yes (tight) |
| q,v r=8 + DoRA | 565,248 | yes |
| LoRA-XS r=64, all 168 modules | 688,128 | yes |

### Inferences
- Best-supported candidates under the cap: (A) all-linear r=1 DoRA (854,016) — matches LoRA Without Regret (all layers, rank 1 enough) plus the RLVR benchmark's best variant; (B) MLP r=2 + attention r=1 plain LoRA (964,608) — more rank where LoRA Without Regret says it matters; (C) all-linear r=1 plain LoRA (549,888) as the safe baseline.
- Confirm on the actual model with `model.print_trainable_parameters()`; Qwen2 q/k/v biases are not trained with bias="none".

### Gaps
- No ablation found for MLP-heavy rank_pattern under GRPO; (B) vs (A) is an empirical question.

## Q4. Does SFT LoRA → GRPO (same adapter continued) work? LR for SFT vs RL phases?

### Takeaway
Warm-start SFT before GRPO is reported as necessary for Qwen2.5-0.5B on hard arithmetic-style tasks (Countdown) because cold GRPO groups are all-wrong (zero advantage). Direct evidence for continuing the same LoRA adapter is thin; it is mechanically standard in PEFT. Typical LRs: LoRA-GRPO 1e-6–1e-5 (r=16–32, alpha 2–4× r); LoRA Without Regret's rule (10x full-FT LR, alpha=32 fixed) implies higher LR at r=1–2.

### Cited Findings
- A Stanford CS224R project reports Qwen2.5-0.5B fails to learn Countdown with RL without warm-starting; rollouts are mostly all-fail or all-success, giving zero GRPO advantage. — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/cs224r_project_final_report__1_.pdf) (search-snippet level; full report not read)
- Qwen2.5-3B Countdown model: SFT first, then GRPO for 300 iterations. — [HF model card](https://huggingface.co/leon2k2k2k/qwen2.5-3b-countdown-sft-grpo)
- Qwen2.5-0.5B-Instruct project: LoRA r=32 on q,v; SFT 1,500 samples × 2 epochs, then GRPO from the SFT checkpoint with LR 1e-5, group 8, KL 0.1, temp 0.6. Judge score 5.93 → 6.40 (SFT) → 7.03 (GRPO). Whether the adapter is continued or new is not stated. — [HF NLP-Project-2](https://huggingface.co/ZalzalaKhan/NLP-Project-2)
- SFT carries O(tokens) bits/episode vs RL O(1), so SFT needs more adapter capacity than RL. — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/); TinyLoRA: SFT needs ~≥1M params to work well. — [arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)
- SFT pushes principal weights and distorts the spectrum; RLVR moves off-principal. — [arXiv 2511.08567](https://www.arxiv.org/pdf/2511.08567)
- Observed LoRA-GRPO LRs: Tina 1e-6 (r32/α128, best of 5e-7…5e-6); RLVR-PEFT benchmark 1e-5 (r32/α64), 5e-6 ≈ 1e-5; HF LLM course Unsloth GRPO 5e-6 cosine, warmup 0.1. — [Tina](https://arxiv.org/html/2504.15777v1); [arXiv 2512.23165](https://arxiv.org/html/2512.23165v2); [HF LLM course ch.12.6](https://huggingface.co/learn/llm-course/en/chapter12/6)
- Unsloth GRPO notebook defaults: all 7 projections, lora_alpha = r. — [AMD ROCm Unsloth GRPO notebook](https://rocm.docs.amd.com/projects/ai-developer-hub/en/v17.0/notebooks/fine_tune/unsloth_Llama3_1_8B_GRPO.html)
- LoRA Without Regret: constant LR, no warmup for RL; LoRA LR ≈ 10x full-FT LR (≈15x for <100 steps). — [Thinking Machines blog](https://thinkingmachines.ai/blog/lora/)

### Inferences
- Effective step size scales with alpha/r × LR. Tina (α/r=4, LR 1e-6) and the benchmark (α/r=2, LR 1e-5) are not comparable without this. At r=1 with alpha=32 (LoRA Without Regret convention), scale = 32; at r=1 with alpha=2 scale = 2 — LR must be re-swept when changing alpha/r.
- Suggested starting sweep for GRPO (inference, not sourced as a single recipe): r=1–2, alpha=32 (TM convention), LR ∈ {1e-5, 3e-5, 1e-4}; or alpha=2r with LR ∈ {5e-6, 1e-5, 5e-5}. The starter's 2e-5 on q,v r8 α16 (scale 2) is in range; the bigger fix is module coverage.
- SFT warm start: keep it short (1 epoch, correct-answer-only traces in the exact output format), LR higher than RL (typical LoRA SFT 1e-4–2e-4; LoRA Without Regret: SFT and RL share the 10x rule, so ratio follows full-FT practice). Then continue the SAME adapter in GRPO (`PeftModel.from_pretrained(..., is_trainable=True)`), lowering LR ~3–10x. This avoids a second adapter eating the 1M budget (two stacked adapters both count if both train).
- Risk: SFT on only 1,800 training questions can collapse output diversity, which reduces GRPO group variance. Watch the fraction of groups with zero reward variance after SFT.
- Qwen2.5-0.5B-Instruct likely already solves easy 2-digit +/−; the warm start mainly fixes format and the 2-digit×2-digit cases. Consider filtering SFT data toward hard items.

### Gaps
- No controlled study found comparing "continue SFT adapter" vs "fresh adapter after merge" for GRPO.
- No source gives an SFT:RL LR ratio specifically for LoRA warm start.
- CS224R report details were seen only as search snippets.
