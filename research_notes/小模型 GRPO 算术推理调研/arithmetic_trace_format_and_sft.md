# Trace format and SFT-then-RL for multi-digit arithmetic in small LMs (Qwen2.5-0.5B-Instruct, ≤128 new tokens)

Scope note: the papers are dated 2025–2026 unless marked **[classic 2023–24]**. Token counts marked **[measured]** come from running the real Qwen2.5-0.5B tokenizer (local HF cache, `transformers` 5.13.1) on 2026-12-03. They are primary evidence, not taken from the literature.

## Q1. Which trace format maximizes multi-digit multiplication accuracy, and how many tokens does each cost?

### Takeaway
The best-supported choice is a compact, numbers-only partial-product trace that writes one operation per line and states every intermediate result explicitly, for example `76*92 = 76*90 + 76*2 = 6840 + 152 = 6992`, then `6992 - 36 = 6956`, then `FINAL: 6956`. On the measured Qwen tokenizer, this costs about 50–60 tokens for the hardest item type, so it fits easily in 128. A full digit-by-digit trace with carries costs about 114 tokens. That is too close to the 128 limit for 3-operand items. Reversed-digit output has evidence only for models trained from scratch or for heavy fine-tuning. It is untested for a 0.5B instruct model with LoRA, and the required `FINAL:` line must be in normal order anyway.

### Cited Findings
- Explicit CoT is "essential" for multi-digit multiplication. Direct prompting "completely fails on larger numbers", while CoT reaches "near-perfect accuracy". The setup was Qwen-2.5-1.5B, fully fine-tuned, using digit-wise partial products followed by summation — [Chain-of-Thought Tokens are Computer Program Variables (arXiv 2505.04955, 2025)](https://arxiv.org/html/2505.04955)
- In the same paper, a **compressed CoT** removes the text-only tokens ("Calculate", "digit", "carry", "Result of", ...) and keeps only numbers and symbols. It loses little accuracy and even "outperform[s] the full CoT setting". The authors conclude that "intermediate results are more important than semantic completeness in CoT" — [arXiv 2505.04955](https://arxiv.org/html/2505.04955)
- The same paper finds a limit on how much computation one CoT step can hold. Merging two adjacent steps raises per-step compute by up to 3x. Accuracy then stays fine for 1–2-digit values but drops "to near 0 on larger number values" — [arXiv 2505.04955](https://arxiv.org/html/2505.04955)
- Standard fine-tuning without CoT does not learn 4x4-digit multiplication; it gets stuck in a local optimum that lacks the needed long-range dependencies. A model that does learn the task caches pairwise partial products in an attention "DAG" and tracks a **running sum**. An auxiliary loss that predicts the running sum lets the model learn the task — [Bai et al., Why Can't Transformers Learn Multiplication? (arXiv 2510.00184, Sep 2025)](https://arxiv.org/abs/2510.00184)
- A small-scale GRPO run on Qwen2.5-0.5B-Instruct (arithmetic word problems) found that "writing one calculation per line seems to be what keeps the arithmetic straight". Of the 24 wrong three-step answers, 14 squeezed the calculation into one line, against 5 of 42 correct ones. Under GRPO, greedy answer length fell from 63 to 47 tokens as the model dropped prose and kept the arithmetic. This is an informal single-seed repo — [voirlabs/grpo-small-reasoner](https://github.com/voirlabs/grpo-small-reasoner)
- A LoRA SFT run on Qwen2.5-0.5B base for `(a + b) * c`, with the intermediate sum written before the multiplication, reached 0.99 test accuracy (100 test items). One stubborn multiplication error remained: `114 * 8 = 892` — [Jeet1922/lora-sft-arithmetic](https://github.com/Jeet1922/lora-sft-arithmetic)
- **[classic 2024]** Little-endian (reversed-digit) fine-tuning ("LEFT") makes the model produce the low digits first, so carries are known before they are needed. It is reported to improve accuracy over the previous SOTA. A third-party review disputes the claimed token savings — [Reverse That Number! (arXiv 2403.05845)](https://arxiv.org/html/2403.05845v1); RevOrder reverses outputs for add/sub and nD×1D multiplication and reports 46% fewer equation errors on GSM8K with LLaMA2-7B — [RevOrder (arXiv 2402.03822)](https://arxiv.org/html/2402.03822v2)
- **[measured]** Token cost of a whole response (trace plus `FINAL:` line) for `76 * 92 - 36` on the Qwen2.5 tokenizer:

| Format | Example (abridged) | Tokens |
|---|---|---|
| Direct answer | `FINAL: 6956` (with echoed question) | ~18 |
| Partial products, one line | `76*92 = 76*90 + 76*2 = 6840 + 152 = 6992` / `6992 - 36 = 6956` / `FINAL` | 58 |
| Split the left operand | `76*92 = 70*92 + 6*92 = 6440 + 552 = 6992` ... | 58 |
| Stepwise, one op per line | `76*90 = 6840` / `76*2 = 152` / `6840 + 152 = 6992` / `6992 - 36 = 6956` / `FINAL` | 60 |
| Four partial products | `70*90 + 70*2 + 6*90 + 6*2 = 6300 + 140 + 540 + 12 = 6992` ... | 78 |
| Digit-by-digit with carries | `76*2: 6*2=12 write 2 carry 1; 7*2+1=15 -> 152` ... | 114 |
| Parentheses item `(43 - 17) * 6` | `43 - 17 = 26` / `26*6 = 156` / `FINAL` | 39 |
| Column addition `47 + 38` | `7+8=15 write 5 carry 1; 4+3+1=8 -> 85` / `FINAL` | 39 |

  Source: local run of `AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")` (same tokenizer as -Instruct).

### Inferences
- Recommended default: the **stepwise, one-op-per-line, numbers-only** format (~60 tokens on the hardest item type). Each line then holds one bounded operation: a 2-digit × 1-digit product, a "×10" shift, or a ≤4-digit addition. This matches the per-step complexity limit in 2505.04955 and the "one calculation per line" observation. It also makes the running-sum structure explicit, as in 2510.00184.
- On the hard 2-digit × 2-digit items, the riskiest step is probably `76*90`, which hides a 2-digit × 1-digit product plus a shift. A cheap variant writes `76*9 = 684` and then `76*90 = 6840`, for about 8 more tokens. With the ~60-token base, this still fits under 128 even for `a*b - c` items. Run an A/B test on a held-out split of the 1,800 questions.
- Avoid the full digit/carry trace for 3-operand items: at 114 tokens, it leaves no margin under the 128-token cap. Truncation means no `FINAL:` line and zero credit. Digit/carry steps could be used only for the partial-product additions if errors cluster there.
- Do not reverse digits. FINAL must be in normal order, the 0.5B model's pretraining prior is big-endian, and the reversal evidence comes from from-scratch or full fine-tuning settings (see Gaps).
- Use the same order-of-operations convention in every trace: first resolve the parentheses, then `*`, then `+`/`-` left to right, one line per reduction. SFT then teaches one fixed procedure.

### Gaps
- No source compares partial products against digit/carry against reversed formats **on a 0.5B pretrained instruct model with LoRA**. All controlled comparisons use from-scratch toy transformers or a 1.5B full fine-tune.
- 2505.04955 reports its accuracy curves only as figures, so the exact percentages could not be extracted.
- No source tests reversed digits on a Qwen2.5 model.

## Q2. How does Qwen2.5 tokenize numbers, and what does that imply for the format?

### Takeaway
Qwen2.5 splits every number into **single-digit tokens**. Its pre-tokenizer regex isolates each `\p{N}` character. Digit-aligned formats are therefore natural, and token cost grows linearly with digit count. There is one subtle cost: a space before a number becomes its own `' '` token, so `6840 + 152 = 6992` costs 15 tokens and `6840+152=6992` costs 13.

### Cited Findings
- **[measured]** The `tokenizer.json` pre-tokenizer of Qwen2.5-0.5B is `Split` with the regex `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`, followed by ByteLevel. The lone `\p{N}` alternative makes each digit a separate pre-token. Source: local file `models--Qwen--Qwen2.5-0.5B/snapshots/*/tokenizer.json`, also downloadable from [Hugging Face Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/tokenizer.json)
- **[measured]** Example splits: `9700` → `['9','7','0','0']`; `76 * 92` → `['7','6',' *',' ','9','2']`; ` = 6992` → `[' =',' ','6','9','9','2']`; `6840+152=6992` → 13 tokens, against 15 with spaces.
- A secondary blog analysis likewise states that Qwen2.5 tokenizes digit-by-digit (token count = digit count) — [Tokenization and the Arithmetic Cliff](https://hongchaozhang-hz.github.io/projects/MI_Arithmetic/). The official Qwen docs pages I checked do not state this explicitly — [Qwen concepts](https://qwen.readthedocs.io/en/v2.5/getting_started/concepts.html), [Qwen tokenization note](https://github.com/QwenLM/Qwen/blob/main/tokenization_note.md)

### Inferences
- Each answer digit is a separate greedy decision, so one wrong digit means an exact-match miss. A format whose last addition has few carries lowers the risk. The `76*90 + 76*2` split also tends to produce a sum with a trailing zero (6840), which simplifies the final addition.
- Writing `a*b` without spaces saves about 1 token per number. That matters only for budget, not accuracy. Keep the spacing identical in every SFT trace so the model learns one surface form. The test inputs use spaces (`47 + 38`), so the trace may echo them as given.

### Gaps
- No direct evidence on whether spaced or unspaced arithmetic is more *accurate* for Qwen2.5-0.5B.

## Q3. Evidence on SFT cold start then RL vs RL only for small models; risks; how much SFT

### Takeaway
The evidence is mixed and depends on the setting. For **format** (always emitting a parseable `FINAL:` line), a short SFT warm start clearly helps, and RL also learns format quickly. For **capability**, one 0.5B study found SFT-then-GRPO *worse* than GRPO alone, while other work finds that SFT with the right structure and internally consistent traces primes RL. The safest plan is a *light* SFT warm start: about 1–2 epochs on your Python-generated traces, with early stopping, a conservative LoRA learning rate, and checks of train pass@k. Then run GRPO on the same 1,800 questions.

### Cited Findings
- On GeneralPoints (an arithmetic card game) and V-IRL, RL with outcome reward generalizes to unseen rule variants, while SFT memorizes. Yet "SFT is still helpful for effective RL training: SFT stabilizes the model's output format, enabling subsequent RL to achieve its performance gains." Published at ICML 2025 — [Chu et al., SFT Memorizes, RL Generalizes (arXiv 2501.17161)](https://arxiv.org/abs/2501.17161), [PMLR](https://proceedings.mlr.press/v267/chu25c.html)
- A rebuttal finds that SFT generalizes as well as RL, or better, when its data are well mixed and scaled. Matching the number of correct rollouts improves SFT a lot, and matching the total rollout budget makes SFT equal to RL — [Rethinking "RL Generalizes, SFT Memorizes": The Role of SFT Data (arXiv 2611.14912; ICML/NeurIPS 2026)](https://arxiv.org/pdf/2611.14912)
- The main 0.5B study (Qwen2.5-0.5B-Instruct, GSM8K training data, about 7K problems):
  - Instruct + GRPO alone scored 54.0 on GSM8K and 32.4 on MATH500.
  - Instruct + SFT (4 epochs) + GRPO scored 45.5 on GSM8K and 13.8 on MATH500, worse than RL alone.
  - SFT or KD alone mostly scored *below* the untouched instruct baseline (45.5 on GSM8K).
  - Base + SFT + RL **collapsed**.
  - The authors conclude that "RL solely achieves the best performance" for instruct models.
  - Caveats: the text and tables disagree in places, and no seed count is given — [Effective Learning for Small Reasoning Models: 0.5B study (arXiv 2506.13404v3)](https://arxiv.org/html/2506.13404v3)
- Results on Qwen2.5-3B-Instruct (Countdown and similar puzzles):
  - A short-CoT SFT warm-up gives a "moderate contribution" to RL, and the gain shrinks on harder tasks.
  - RL is "largely unaffected by the correctness" of SFT traces, so structure matters more than correctness.
  - **Shuffled** (question/answer mismatched) SFT data made later RL fail completely (0.0%), so internal consistency is critical.
  - With fewer than about 5K demonstrations, RL picked up only weak reward signal within 60–80 steps (shuffled setting).
  - [How Much Backtracking is Enough? (arXiv 2505.24273)](https://arxiv.org/html/2505.24273v1)
- Llama-3.2-3B fails under RL on Countdown, where Qwen-2.5-3B succeeds. Priming Llama with SFT traces that show reasoning behaviors (verification, backtracking) lets RL match Qwen. The behaviors matter more than the correctness of the solutions. Published at COLM 2025 — [Gandhi et al., Cognitive Behaviors that Enable Self-Improving Reasoners (arXiv 2503.01307)](https://arxiv.org/abs/2503.01307)
- RL improves pass@128 only when pre-training leaves headroom **and** the RL data sit at the model's "edge of competence". Gains vanish on tasks that are already solved or too hard. Mid-training plus RL beats RL alone by 10.8% on OOD-hard tasks. Process-level rewards reduce reward hacking. Setup: 100M-parameter models on synthetic arithmetic dependency-graph tasks, ICML 2026 spotlight — [Zhang, Neubig & Yue, On the Interplay of Pre-Training, Mid-Training, and RL (arXiv 2512.07783)](https://arxiv.org/abs/2512.07783)
- TinyZero (R1-Zero-style RL on Countdown): the README forks state that for **Qwen2.5-0.5B base** "it does not learn reasoning". The author reports that 0.5B "guesses a solution and stops", and that search and self-verification appear only from 1.5B up — [TinyZero fork README](https://github.com/vra/TinyZero), [Jiayi Pan thread](https://threadreaderapp.com/scrolly/1882839370505621655)
- **[2025, primary]** DeepSeek-R1 used a small "cold-start" set of long-CoT data before RL to improve readability and stabilize early RL. It also reports that distilling a stronger model into small models beat running large-scale RL on the small models directly — [DeepSeek-R1 (arXiv 2501.12948)](https://arxiv.org/abs/2501.12948)
- Two informal Qwen2.5-0.5B results show how much of the gain is format:
  - In a GRPO run, about 15 of the 37 points gained were format learning. The base model scored 66% with lenient last-number parsing against 50.5% with strict parsing, and the format reward saturated in about 20 steps. Learning stalled around step 40, when `reward_std` fell to about 0.03–0.1 because groups were all right or all wrong. The group size was G=4 — [voirlabs/grpo-small-reasoner](https://github.com/voirlabs/grpo-small-reasoner)
  - In a LoRA SFT run, the base model scored 0% strict but 88/100 lenient. The SFT gain was "mostly format, partly skill". Setup: rank 8 on q/v, 540,672 trainable params, 1,000 examples, 125 steps — [Jeet1922/lora-sft-arithmetic](https://github.com/Jeet1922/lora-sft-arithmetic)

### Inferences
- Your setting differs from the negative 0.5B result in 2506.13404. That study's SFT data were free-form GSM8K solutions over 4 epochs. Your SFT targets are **deterministic, programmatically correct, internally consistent** traces in one fixed procedure. This is closer to the "structure + consistency" regime where warm starts help (2505.24273, 2503.01307, and 2501.17161's format stabilization).
- The main SFT risk is entropy collapse: after many epochs on 1,800 items, the model memorizes the train answers. GRPO groups on train questions then become all-correct, with zero advantage and no signal (cf. the voirlabs stall). Mitigations:
  1. Stop SFT when train-set *greedy* accuracy is high but sampled pass@1 at T≈1 is still well below 100%. Keep a held-out slice (e.g., 200 of the 1,800) for validation.
  2. Use 1–2 epochs, not 4.
  3. Use a larger GRPO group (G=8–16), and filter or upweight questions whose group accuracy is strictly between 0 and 1. This is the "edge of competence" from 2512.07783.
- RL-only from the instruct model is a fair baseline to run. A 2-digit × 2-digit item is easy enough that the 0.5B model has nonzero pass@k, which GRPO needs. Even so, RL-only must learn the strict `FINAL:` line and the 128-token budget by itself, which wastes early steps. SFT gets both nearly for free.
- The 2512.07783 result suggests a process-style check would help. One option is a small reward for each correct intermediate line, verified by Python. The reasoning is ungraded at inference, but rewarding it during RL may keep the traces faithful.

### Gaps
- No study found that sweeps SFT epochs or data size for a 0.5B model on pure arithmetic before GRPO. No study tests the LoRA ≤1M-parameter regime specifically.
- The DeepSeek-R1 claims are from the paper's well-known content. The page was linked but not re-fetched in this session.

## Q4. Baseline accuracy of Qwen2.5-0.5B-Instruct on 2-digit × 2-digit multiplication, and what RL/SFT achieved

### Takeaway
Qwen2.5-0.5B-Instruct with greedy decoding and a direct answer (no CoT) gets **55.0%** on all products with operands ≤ 99. Its "zero-error horizon" is **0**: it even fails `1*1`. The strict 2-digit × 2-digit subset will be lower than 55%, because the 1-digit cases inflate the average. No source reports multiplication accuracy before and after GRPO for this model.

### Cited Findings
- Results for Qwen2.5-Instruct on multiplication of all pairs with max(a,b) ≤ 99, greedy decoding, baseline prompt "Answer with only the integer." on `{a}*{b}=`:

| Model size | Accuracy | Zero-error horizon |
|---|---|---|
| 0.5B | 55.0% | 0 |
| 1.5B | 75.9% | 20 |
| 3B | 79.3% | 15 |
| 7B | 93.2% | 22 |

  The zero-error horizon of the 0.5B model varies by prompt from 0 to 10, with mean 3.4 — [Sato, Even GPT-5.2 Can't Count to Five: Zero-Error Horizons (arXiv 2601.15714, Jan 2026)](https://arxiv.org/html/2601.15714)
- The 0.5B paper reports a Qwen2.5-0.5B-Instruct baseline of 45.5 on GSM8K, and 54.0 after GRPO — [arXiv 2506.13404v3](https://arxiv.org/html/2506.13404v3)
- Informal Qwen2.5-0.5B-Instruct GRPO results on 1–3-step arithmetic word problems, with LoRA, 100 steps, and G=4:
  - Test pass@1 rose from 50.5% to 88%, and pass@4 on validation from 69% to 99%.
  - 2-step problems went from 48% to 100%, and 3-step from 5% to 64%.
  - [voirlabs/grpo-small-reasoner](https://github.com/voirlabs/grpo-small-reasoner)

### Inferences
- With CoT decomposition, each step becomes 2-digit × 1-digit, where the 0.5B model is much more reliable than on direct 2×2. The step-by-step trace should therefore move the hard items well above the ~55% direct-answer baseline. This is not measured. Measure it zero-shot on your 1,800 items with your trace prompt before any training.

### Gaps
- No published per-category (2×2 only) accuracy for Qwen2.5-0.5B-Instruct, with or without CoT.
- No published SFT+GRPO multiplication result on this exact model. A search for "Qwen2.5-0.5B GRPO multiplication" returned only word-problem and GSM8K runs.

## Q5. Mechanistic findings on how LLMs do arithmetic, and what they suggest for format

### Takeaway
Pretrained LLMs compute arithmetic with a "bag of heuristics" and Fourier/helix number features, not a carry algorithm. These features suit approximate magnitude and modular (last-digit) cues, but are unreliable for exact multi-digit products in one step. The fix is to externalize the algorithm into small explicit steps, so each step stays within what the heuristics handle reliably.

### Cited Findings
- **[classic 2024; ICLR 2025]** LLMs do arithmetic with neither robust algorithms nor memorization. A sparse set of neurons implements heuristics, each matching an input pattern such as an operand range or last digit to an output. The heuristic mechanism dominates from early in training — [Nikankin et al., Arithmetic Without Algorithms (arXiv 2410.21272)](https://arxiv.org/html/2410.21272v2), [ICLR 2025](https://iclr.cc/virtual/2025/poster/29843)
- **[classic 2024; NeurIPS 2024]** Pretrained LLMs add with Fourier features: MLPs estimate magnitude with low frequencies, and attention handles modular (digit) addition with high frequencies — [Zhou et al., Pre-trained LLMs Use Fourier Features (NSF PAR copy)](https://par.nsf.gov//servlets/purl/10564982)
- **[2025]** Mid-sized LLMs represent numbers on a generalized helix and add with a "Clock" algorithm — [Kantamneni & Tegmark, Language Models Use Trigonometry to Do Addition (arXiv 2502.00873)](https://arxiv.org/pdf/2502.00873v1)
- **[2025]** Models that do learn multiplication use Fourier-basis digit representations and Minkowski sums of digit pairs for partial products, plus a running sum. Standard fine-tuning fails to find this solution without help — [arXiv 2510.00184](https://arxiv.org/abs/2510.00184)
- **[2025]** The "shortcut" error is the largest single category in multiplication CoT interventions: 1,291 of 2,616 failures. It is followed by addition errors (767) — [arXiv 2505.04955](https://arxiv.org/html/2505.04955)

### Inferences
- Heuristics give good magnitude estimates but poor exactness on middle digits. A trace that writes each partial product and each addition explicitly turns every hard step into a lookup-scale 2-digit × 1-digit or column-add operation. This plays to the heuristic regime instead of fighting it.
- Explicit running sums act like the auxiliary "running sum" signal that made multiplication learnable in 2510.00184. With only 1,800 questions, the explicit trace is the cheapest available inductive bias.
- Addition errors are the second-largest failure class. The 4-digit + 3-digit sum (e.g., `6840 + 152`) deserves monitoring. If it dominates the errors after SFT, add a carry-explicit sub-step only for that line; with the ~60-token base, it still fits under 128.

### Gaps
- None of the mechanistic studies used a 0.5B model or examined LoRA fine-tuning effects on these circuits.
