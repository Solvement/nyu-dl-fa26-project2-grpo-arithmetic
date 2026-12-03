# Open-source projects for small-model GRPO/RLVR and single-GPU throughput

Context: Qwen2.5-0.5B-Instruct, LoRA ≤1M params, GRPO on 1,800 integer-arithmetic questions, greedy decode ≤128 tokens at test. Starter stack: TRL 0.18.1 + PEFT 0.15.2 + transformers 4.52.4, HF generate, G=4, 64 completion tokens. Hardware: 1× L4 24GB or 1× A100 40GB (Slurm + Singularity), Colab. Research date: 2026-12-03. Star counts and last-push dates come from the GitHub API on that date (`gh api repos/<owner>/<repo>`).

## Q1. Which repos are the best references, and what do we borrow from each?

### Takeaway
TRL itself is the best base: version 0.18.1 (our pinned version) already has vLLM colocate mode with PEFT weight sync, so we can get the main speedup without a framework change. Unsloth is the best single-GPU alternative for LoRA GRPO. verl, OpenRLHF, TinyZero, simpleRL-zoo, oat and prime-rl are multi-GPU, Ray-based or full-finetune frameworks; borrow their recipes (loss variants, reward design, hyperparameters), not their code.

### Cited Findings

Ranked list (stars / last push on 2026-12-03, from GitHub API):

| Rank | Repo | Stars | Last push | LoRA | Single GPU | vLLM | What to borrow |
|---|---|---|---|---|---|---|---|
| 1 | [huggingface/trl](https://github.com/huggingface/trl) | 19,896 | 2026-12-03 | Yes (PEFT) | Yes | Colocate + server | The trainer itself; colocate mode; `generation_batch_size` / `steps_per_generation`; `loss_type` variants |
| 2 | [unslothai/unsloth](https://github.com/unslothai/unsloth) | 80,699 | 2026-12-03 | Yes (core feature) | Yes (main target) | `fast_inference=True` (embedded vLLM, shared weights) | Drop-in single-GPU GRPO with less VRAM; Qwen2.5 (3B) GRPO notebook |
| 3 | [huggingface/open-r1](https://github.com/huggingface/open-r1) | 26,497 | 2026-10-26 | Via TRL | Mostly multi-GPU recipes | Via TRL | Reward functions (accuracy/format) and GRPO YAML recipes built on TRL |
| 4 | [verl-project/verl](https://github.com/verl-project/verl) (was volcengine/verl) | 24,447 | 2026-12-03 | Yes (see HF blog) | Possible, Ray overhead | vLLM/SGLang | Algorithm references (GRPO, DAPO, Dr. GRPO); LoRA handbook |
| 5 | [Jiayi-Pan/TinyZero](https://github.com/Jiayi-Pan/TinyZero) | 13,268 | 2026-02-27 | No (full FT) | Yes, ≤1.5B | vllm==0.6.3 | Countdown **and multiplication** tasks; reward code; warning about 0.5B |
| 6 | [OpenPipe/ART](https://github.com/OpenPipe/ART) | 10,908 | 2026-12-03 | Yes (built on Unsloth) | Yes | Yes | Agent-RL wrapper; low relevance for us |
| 7 | [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | 10,201 | 2026-11-27 | Yes | Ray-based, multi-GPU focus | Yes | Low relevance on one GPU |
| 8 | [modelscope/ms-swift](https://github.com/modelscope/ms-swift) | 16,221 | 2026-12-03 | Yes | Yes | Yes | Alternative GRPO CLI; not needed |
| 9 | [hiyouga/EasyR1](https://github.com/hiyouga/EasyR1) | 5,222 | 2026-11-08 | — | — | Yes | verl fork; low relevance |
| 10 | [PrimeIntellect-ai/verifiers](https://github.com/PrimeIntellect-ai/verifiers) | 4,828 | 2026-12-03 | — | — | — | Reward/environment abstraction; low relevance |
| 11 | [hkust-nlp/simpleRL-reason](https://github.com/hkust-nlp/simpleRL-reason) (SimpleRL-Zoo) | 3,880 | 2025-12-23 | No | Needs 1× A100/H100-80G for 0.5B | Yes (verl) | 0.5B hyperparameters and baseline numbers |
| 12 | [PrimeIntellect-ai/prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) | 2,290 | 2026-12-03 | — | Async, multi-GPU focus | Yes | Low relevance |
| 13 | [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL) | 2,177 | 2026-12-03 | — | — | Yes | Low relevance |
| 14 | [Open-Reasoner-Zero](https://github.com/Open-Reasoner-Zero/Open-Reasoner-Zero) | 2,104 | 2025-06-02 (stale) | — | — | Yes | Low relevance |
| 15 | [policy-gradient/GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero) | 1,925 | 2025-04-18 (stale) | No | Yes | No | Minimal from-scratch GRPO, readable |
| 16 | [lsdefine/simple_GRPO](https://github.com/lsdefine/simple_GRPO) | 1,722 | 2025-11-21 | — | — | — | Minimal GRPO, readable |
| 17 | [sail-sg/understand-r1-zero](https://github.com/sail-sg/understand-r1-zero) (Dr. GRPO) | 1,291 | 2025-08-27 | No | No (8× A100-40G) | vllm 0.8.4 + oat | Dr. GRPO loss (already in TRL as `loss_type="dr_grpo"`) |
| 18 | [sail-sg/oat](https://github.com/sail-sg/oat) | 678 | 2026-01-29 | — | — | Yes | Low relevance |
| 19 | [McGill-NLP/nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment) | 651 | 2025-10-07 | No | "RL from scratch with 1 GPU" | Yes | Single-file GRPO for reading; batch sizes tuned for A100-80G |

Repo-specific facts:
- TinyZero is "a reproduction of DeepSeek R1 Zero in countdown and multiplication tasks", built on veRL. Its single-GPU mode "works for model <= 1.5B" and the README says "For Qwen2.5-0.5B base, we know it fails to learn reasoning." It pins `vllm==0.6.3` and sets `VLLM_ATTENTION_BACKEND=XFORMERS` (old stack, early 2025) — [TinyZero README](https://github.com/Jiayi-Pan/TinyZero)
- SimpleRL-Zoo trained Qwen2.5-0.5B (base) with rule-based reward on 8K GSM8K/MATH examples: average 12.5 → 22.5 (GSM8K 36.7 → 49.5). Minimum hardware for 0.5B is "a single H/A100-80G GPU". Uses verl + Ray + vLLM; `kl_loss_coef=1e-4` for 0.5B–14B; `rollout_n 8` — [simpleRL-reason README](https://github.com/hkust-nlp/simpleRL-reason)
- understand-r1-zero trains with Dr. GRPO on oat (`vllm==0.8.4`, `oat-llm==0.1.3.post1`), tested on 8× A100-40G, uses `--vllm_sleep --vllm_gpu_ratio 0.35`, `train_batch_size 128`, `rollout_batch_size 128` — [understand-r1-zero README](https://github.com/sail-sg/understand-r1-zero)
- nano-aha-moment: "RL for LLM from Scratch with 1 GPU"; 3B model reaches ~60% on Countdown; batch sizes "optimized for 4xA100 80GB" — [nano-aha-moment README](https://github.com/McGill-NLP/nano-aha-moment)
- A verl + LoRA + GRPO engineering handbook for Qwen2.5 exists on the HF blog (multi-GPU) — [HF blog, Weyaxi](https://huggingface.co/blog/Weyaxi/engineering-handbook-grpo-lora-with-verl)
- Unsloth publishes a Qwen2.5 (3B) GRPO Colab notebook — [Unsloth notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_(3B)-GRPO.ipynb); current tutorial notebooks list Qwen3 (4B) Advanced and Llama 3.2 (3B) Advanced GRPO LoRA — [Unsloth GRPO tutorial](https://unsloth.ai/docs/basics/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo)
- Unsloth tutorial recommends at least 300 GRPO steps (~30 min) and supports `loss_type` `bnpo`/`grpo`/`dr_grpo`/`dapo`, `epsilon_high`, `mask_truncated_completions=True` — [Unsloth GRPO tutorial](https://unsloth.ai/docs/basics/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo)

Repos doing GRPO on arithmetic with Qwen2.5-0.5B (all tiny, unvetted, treat as anecdotes):
- **ai-vaibhavv/llm-lu2** (0 stars, pushed 2026-11-29): TRL `GRPOTrainer` + LoRA on Qwen2.5-0.5B-Instruct, "arithmetic questions", 30% → 68% on 100 test questions with greedy decoding, max 512 new tokens, boxed-answer prompt. LoRA rank 16 = 8.8M params (above our 1M cap). Trained on an RTX PRO 6000 96GB using ~60GB. Structure looks like a course assignment very close to ours (given `evaluate_checkpoint.py`, report.pdf, 100-question test) — [llm-lu2 README](https://github.com/ai-vaibhavv/llm-lu2)
- kishorhange111/grpo-from-scratch: GRPO and Dr. GRPO with hand-written LoRA on Qwen2.5-0.5B, "resumable across GPU sessions"; no accuracy in snippet — [repo](https://github.com/kishorhange111/grpo-from-scratch)
- voirlabs/grpo-small-reasoner: GRPO + LoRA + TRL on Qwen2.5-0.5B-Instruct for arithmetic word problems, on CPU — [repo](https://github.com/voirlabs/grpo-small-reasoner)
- Jeet1922/lora-sft-arithmetic: **SFT** (not GRPO) LoRA on Qwen2.5-0.5B for `(a + b) * c` problems, 0% → 99% while training 0.11% of params — [repo](https://github.com/Jeet1922/lora-sft-arithmetic)
- XXG666/grpo-reward-design: GRPO + LoRA on Qwen2.5-0.5B, GSM8K, single laptop GPU; studies correctness/format/partial-credit rewards and reward hacking — [repo](https://github.com/XXG666/grpo-reward-design)

### Inferences
- TinyZero's "0.5B base fails" note applies to the base model and long-CoT Countdown. Our model is the Instruct variant with short answers, and llm-lu2 shows +38 pp on a similar arithmetic set, so 0.5B-Instruct + LoRA GRPO is viable.
- Big frameworks (verl, OpenRLHF, prime-rl, NeMo-RL, oat) need Ray or multi-GPU and do full fine-tuning by default. Porting cost is high for a 1-GPU, LoRA-capped task. Borrow only ideas: Dr. GRPO / DAPO loss, low or zero KL, larger rollout batches.
- llm-lu2's +38 pp came with 8.8M LoRA params and 512 tokens. With ≤1M params (e.g., rank 1–2 on all linear layers, or rank ~8 on q/v only) and 128 tokens, expect less; this is untested.

### Gaps
- No repo reported GRPO accuracy on pure integer multiplication with Qwen2.5-0.5B-Instruct under a ≤1M-param LoRA cap.
- TinyZero's multiplication results were not reported in the README section I read.
- Star counts for the small arithmetic repos other than llm-lu2 were not checked.

## Q2. LoRA, single-GPU and vLLM support; config defaults for 0.5B

### Takeaway
TRL 0.18.1 already supports `use_vllm=True, vllm_mode="colocate"` with a PEFT model: it merges the adapter, pushes weights into the in-process vLLM, then unmerges. Defaults in 0.18.1 differ from current TRL (1.x): `beta=0.04`, `loss_type="bnpo"`, `num_generations=8`, `max_completion_length=256`, `vllm_gpu_memory_utilization=0.3`.

### Cited Findings
- Colocate mode arrived in TRL v0.18.0 (PR #3394, released 2025-05-28). Release notes also list "PEFT support for Liger GRPO" (PR #3355) and `kv_cache_dtype` support for vLLM — [TRL v0.18.0 release](https://github.com/huggingface/trl/releases/tag/v0.18.0); [HF blog "No GPU left behind", 2025-06-03](https://huggingface.co/blog/vllm-colocate)
- v0.19.0 (2025-06-21) added a `vllm_gpu_memory_utilization` recommendation script and fixed `max_prompt_length` truncation with vLLM — [TRL v0.19.0 release](https://github.com/huggingface/trl/releases/tag/v0.19.0)
- TRL v0.18.1 source (`grpo_trainer.py`): colocate creates `LLM(model=..., gpu_memory_utilization=vllm_gpu_memory_utilization, max_num_seqs=per_device_train_batch_size * vllm_tensor_parallel_size * gradient_accumulation_steps, max_model_len=max_prompt_length + max_completion_length, distributed_executor_backend="external_launcher")`. For PEFT models, weight sync calls `self.model.merge_adapter()`, `llm_model.load_weights(...)`, then `self.model.unmerge_adapter()` — [grpo_trainer.py @ v0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_trainer.py)
- TRL v0.18.1 `GRPOConfig` defaults: `num_generations=8`, `max_completion_length=256`, `generation_batch_size=None` (defaults to effective train batch), `steps_per_generation=None` (defaults to `gradient_accumulation_steps`), `temperature=1.0`, `vllm_gpu_memory_utilization=0.3`, `beta=0.04`, `num_iterations=1`, `epsilon=0.2`, `epsilon_high=None`, `scale_rewards=True`, `loss_type="bnpo"`, `use_liger_loss` exists — [grpo_config.py @ v0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_config.py)
- TRL v0.18.1 `setup.cfg` requires `transformers>=4.50.0`, `peft>=0.8.0`, `vllm>=0.8.3` (Python < 3.13) — [setup.cfg @ v0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/setup.cfg)
- Current TRL main (latest release v1.19.0, 2026-11-25 per GitHub API): `loss_type` default `"dapo"`, `beta=0.0`, `scale_rewards="group"`, `num_generations=8`, `vllm_importance_sampling_correction=True` (mode `"sequence_mask"`, clip max 3.0), plus `use_transformers_continuous_batching` as an in-process alternative to vLLM — [TRL GRPO docs (main)](https://huggingface.co/docs/trl/main/en/grpo_trainer); [TRL releases](https://github.com/huggingface/trl/releases)
- Current TRL main supports only vLLM 0.23.0–0.34.x; colocate is the default `vllm_mode`; server mode now uses `vllm serve` with NCCL weight transfer (`trl vllm-serve` is deprecated) — [TRL vLLM integration docs](https://huggingface.co/docs/trl/main/en/vllm_integration)
- Unsloth single-GPU GRPO: `FastLanguageModel.from_pretrained(..., fast_inference=True, max_lora_rank=32, gpu_memory_utilization=0.9–0.95)`, `UNSLOTH_VLLM_STANDBY=1`; vLLM and training share one weight copy; Qwen2.5-3B on A100 40GB with 8 generations reached ~6K context without Standby and 10K+ with it, versus ~1K for TRL at the same batch size — [Unsloth Memory Efficient RL](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl.md)

### Inferences
- Staying on TRL 0.18.1 is the lowest-risk path: add `vllm` (0.8.5 or 0.9.x era wheel) and flip two flags. Upgrading to TRL 1.x forces vLLM ≥0.23 and changes default loss/KL semantics, which changes experiment comparability.
- In 0.18.1, `max_num_seqs` is tied to `per_device_train_batch_size × gradient_accumulation_steps`, so the vLLM batch only grows if the training batch grows. Set those two, not only `generation_batch_size`.
- `max_model_len = max_prompt_length + max_completion_length`; set `max_prompt_length` to a real bound (e.g., 128–256) so the KV cache is small. Do not leave it `None` in colocate mode.
- The 0.18.1 default `beta=0.04` loads a reference model (for PEFT, by disabling adapters). Setting `beta=0.0` skips the reference forward pass and is now the TRL default; it is a free speedup if KL is not needed.

### Gaps
- No official TRL table of 0.5B-specific defaults exists. open-r1 recipe YAMLs for small models were not read.
- Exact vLLM version that pairs cleanly with transformers 4.52.4 + TRL 0.18.1 was not verified; one blog commenter reported a working stack of vllm 0.8.5 + transformers 4.53 + accelerate 1.4.0 ([HF blog comments](https://huggingface.co/blog/vllm-colocate)).

## Q3. Throughput recipe on one L4 / A100 for 0.5B + LoRA

### Takeaway
Generation with HF `generate` is the bottleneck. Switch to vLLM colocate (already in TRL 0.18.1), launch with `accelerate launch` or `torchrun --nproc_per_node 1`, grow the rollout batch (e.g., 64 prompts × G), set `beta=0`, and optionally reuse each rollout for 2 optimizer passes (`num_iterations=2`). Unsloth is the fallback if colocate is unstable.

### Cited Findings
- TRL docs: "Online methods generate completions during training, and generating them with the model's own `generate` is the bottleneck. vLLM serves those completions far faster" (PagedAttention) — [TRL vLLM integration](https://huggingface.co/docs/trl/main/en/vllm_integration)
- Colocate vs server speedups (multi-GPU benchmarks, not single-GPU vs HF generate): 1.5B up to 1.43×, 7B up to 1.35× (batch sweep), up to 1.73× with higher TP for 7B; higher TP hurt the 1.5B model ("avoid over-sharding small models") — [HF blog "No GPU left behind"](https://huggingface.co/blog/vllm-colocate)
- Colocate must be launched with `torchrun`/Accelerate; plain `python3` hit missing `RANK`/`LOCAL_RANK` errors (author confirmed) — [HF blog comments](https://huggingface.co/blog/vllm-colocate). A Modal GRPO example sets `RANK=0`, `LOCAL_RANK=0` and `MASTER_PORT` for single-process colocate training — [Modal GRPO TRL example](https://frontend-deadbeef.modal.com/docs/examples/grpo_trl)
- Sleep mode: TRL used vLLM level-2 sleep (unloads weights and KV cache) for colocate; at the blog's time `sleep()` was "not yet fully integrated" upstream. Current docs expose `vllm_enable_sleep_mode=True` as the OOM fallback — [HF blog](https://huggingface.co/blog/vllm-colocate); [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- Speed tips from TRL docs: use vLLM; tune `vllm_gpu_memory_utilization` (default 0.3 in colocate) with the [HF Space recommender](https://huggingface.co/spaces/trl-lib/recommend-vllm-memory), +0.05–0.1 buffer; keep importance-sampling correction on — [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- `generation_batch_size` and `steps_per_generation` are mutually exclusive; `steps_per_generation` defaults to `gradient_accumulation_steps`; `num_iterations` (μ) reuses a generated batch for several optimization passes — [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- Axolotl docs say colocate is "significantly slower than server mode" because generation and training cannot overlap, and practical only up to ~3B on a 24 GB GPU — summarized via search from [Axolotl vLLM serving docs](https://docs.axolotl.ai/docs/vllm_serving.html) (not opened directly)
- Unsloth: vLLM rollout ~10% faster via custom `torch.compile` flags, RL ~10% faster from kernels; claims 50–90% less VRAM than other FA2 setups; tested GPUs include T4 and A100 40GB — [Unsloth Memory Efficient RL](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl.md)
- Known colocate issues: LoRA reported working by one commenter; failures reported for 4-bit QLoRA (`Params4bit`), DeepSpeed ZeRO-3 + LoRA `modules_to_save`, and FSDP + LoRA — [HF blog comments](https://huggingface.co/blog/vllm-colocate)

Concrete recipe (TRL 0.18.1, one GPU). The values are starting points derived from the sources above, not benchmarked:

```python
# launch: accelerate launch --num_processes 1 train.py   (or torchrun --nproc_per_node 1)
GRPOConfig(
    use_vllm=True, vllm_mode="colocate",
    vllm_gpu_memory_utilization=0.35,   # L4: 0.5B bf16 weights ~1 GB; rest for KV cache
    max_prompt_length=192, max_completion_length=128,  # match test budget; keeps KV small
    num_generations=8,                   # G=4 -> 8: better advantage signal; vLLM makes it cheap
    per_device_train_batch_size=64,      # 8 prompts x 8 completions per micro-step
    gradient_accumulation_steps=4,       # -> 256 completions per rollout; vLLM max_num_seqs=256
    num_iterations=2,                    # reuse each rollout twice (clipped surrogate)
    beta=0.0,                            # no ref-model forward pass
    loss_type="dr_grpo",                 # or "bnpo"; avoids length bias
    bf16=True, gradient_checkpointing=False,  # 0.5B fits; checkpointing costs ~30% speed
    logging_steps=5, save_steps=50,
)
```

### Inferences
- Expected gain vs HF `generate`: no source measures 0.5B single-GPU colocate vs HF generate. The colocate blog numbers (1.35–1.73×) compare against vLLM server mode, not HF generate. From the TRL claim that generation dominates, a several-fold end-to-end gain is plausible but must be measured (log `train/global_step` per minute before and after).
- L4 (Ada, sm_89) supports bf16 and the vLLM/FlashAttention kernels that need sm_80+; A100 (sm_80) also. Prefer bf16 on both. (General hardware knowledge, not verified against a source in this pass.)
- Singularity: use a CUDA 12.x image and install `vllm` wheels built for CUDA 12; run with `--nv`. vLLM imports Triton and compiles kernels on first run; cache dirs (`~/.cache/vllm`, `~/.triton`) must be writable — bind a scratch dir. Not verified against docs here.
- GCP idle shutdown (low utilization for 20 min): colocate keeps one process busy on the GPU. Risky phases are model download, dataset preprocessing and CPU-side eval. Pre-download the model into the image or scratch, and run periodic eval with vLLM/greedy on GPU, not a slow per-sample HF loop.
- With 1,800 questions and 256 completions per rollout at G=8 (32 prompts), one epoch is ~56 rollouts. 0.5B LoRA backward on 256×~300 tokens is small; the GPU will likely be underused, so raise `per_device_train_batch_size` until memory is ~80% used.
- If 0.18.1 colocate fails (env var or vLLM version issues), fallback order: (1) Unsloth `fast_inference=True` with its pinned TRL; (2) upgrade to TRL 1.x with vLLM 0.23–0.34; (3) stay on HF generate but set `generation_batch_size` large and `num_iterations>1` to amortize generation.

### Gaps
- No measured tokens/s or steps/min for Qwen2.5-0.5B GRPO on an L4 or A100 40GB was found.
- Unsloth's support status for Qwen2.5-0.5B-Instruct with `fast_inference` was not confirmed from docs (only the 3B notebook).
- Whether Unsloth's LoRA targets can be restricted enough to meet the ≤1M param cap was not checked (it should, via `target_modules` and `r`, but untested).

## Q4. Public solutions from similar courses or competitions

### Takeaway
No NYU-affiliated public solution was found. The closest analog is llm-lu2 (likely another course assignment with the same shape). Stanford CS224R project reports use Qwen2.5-0.5B with SFT/RLOO/GRPO on Countdown and math and are the best "lessons learned" corpus.

### Cited Findings
- llm-lu2: Qwen2.5-0.5B-Instruct, TRL GRPO + LoRA, arithmetic, 30% → 68% (greedy, 512 tokens). Two rewards: correct answer and boxed format. Validation split scored during training with the given evaluator — [llm-lu2](https://github.com/ai-vaibhavv/llm-lu2)
- Stanford CS224R (Spring 2025) default project used Qwen2.5-0.5B with SFT then RLOO on Countdown; many final reports are public — e.g., [report 1](https://cs224r.stanford.edu/projects/pdfs/cs224r_project_final_report__1_.pdf), [Moorthy & Ma](https://cs224r.stanford.edu/projects/pdfs/CS_224R___Final_Report__Moorthy__Ma___1_.pdf), [Yu & Ranjith](https://cs224r.stanford.edu/projects/pdfs/Timothy%20Yu%20Yash%20Ranjith%20submission_416252642/CS224R_Final_Paper.pdf); HF checkpoint example [ba144220/cs224r-default-project-rloo](https://huggingface.co/ba144220/cs224r-default-project-rloo)
- A UC eScholarship paper proposes an improved GRPO post-training framework for small LMs — [eScholarship](https://escholarship.org/uc/item/5xj0h9xd)
- HF model cards report small-model results: SFT → GRPO LoRA on Qwen2.5-0.5B-Instruct for GSM8K on a Kaggle T4; another reports LoRA GRPO raising GSM8K zero-shot from 0.345 (after SFT) to 0.416 and notes "arithmetic slips are common" at 0.5B — found via [search](https://huggingface.co/towardtype1/qwen2.5-0.5b-gsm8k) (card not opened directly; attribution of the two numbers to specific cards is from the search summary)
- SFT-only baseline: LoRA SFT on `(a + b) * c` reaches 99% on Qwen2.5-0.5B — [Jeet1922/lora-sft-arithmetic](https://github.com/Jeet1922/lora-sft-arithmetic)

### Inferences
- Lessons that repeat across these sources: (1) format reward + correctness reward; (2) a held-out validation split scored with the exact test evaluator; (3) warm-start SFT before RL helps 0.5B (CS224R pattern, Jeet1922's 99% SFT result); (4) watch for reward hacking with partial-credit rewards (XXG666).
- If the course allows SFT data generated from the training questions, a short SFT warm start followed by GRPO is likely stronger than GRPO alone at 0.5B.
- For Kaggle AIMO-style small-model RL, no directly relevant public write-up was found in this pass.

### Gaps
- No earlier-semester NYU Deep Learning Project 2 solution was found; Kaggle discussion pages were not searched.
- AIMO-specific small-model RL lessons were not researched (out of scope for tool budget).
