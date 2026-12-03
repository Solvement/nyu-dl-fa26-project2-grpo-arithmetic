# 补信号、覆盖 MLP、短轨迹：0.5B GRPO 提分配方

**结论先行：** 在这个任务里，最可能提分的是三处改动，而不是换一个更新的 GRPO loss。第一，**给 GRPO 足够多的非零梯度组**：把 G 从 4 提到 8–16，并按通过率筛选、加权 1,800 道题。G=4 时，大多数简单题的组内奖励全相同，得不到梯度。第二，**把 LoRA 预算从 q/v 移到 MLP**。在 1M 上限内，可以用 MLP r=2 + attention r=1（964,608 参数），或 all-linear r=1（549,888 参数）。第三，**做一次轻量 SFT 热启动**：用 Python 生成"每行一个运算、只写数字"的确定性轨迹，约 60 token。同时把 `max_completion_length` 从 64 提到 128，与推理预算一致。starter 的 64 token 对最难的 `a*b - c` 题几乎没有余量。算法层面，TRL 0.18.1 已有 `loss_type="dr_grpo"`、`scale_rewards=False`、`beta=0.0` 和 vLLM colocate，不必升级框架就能用上 Dr. GRPO 和主要的吞吐改进。证据有一个重要边界：没有任何来源在 Qwen2.5-0.5B-Instruct 上对纯整数算术做过 loss 变体、LoRA 放置或 SFT→GRPO 的受控消融。所以下文的配方是"把 1.5B–32B 上的证据迁移到 0.5B"。每一项都标明是【来源】还是【推断】，并由后面的实验计划逐项验证。验证必须包含 format-only 和 random-reward 两个对照。

## 推荐配方一览

下表把各子目标的最强做法合成为一个配方。"依据"一列中，【来源】表示有文献或源码直接支持这个设定，【推断】表示由多个来源组合、或从更大模型迁移得出的判断。

| 维度 | starter | 推荐（主线） | 依据 |
|---|---|---|---|
| TRL 版本 | 0.18.1 | 保持 0.18.1，加装 vLLM（0.8.5 前后的版本） | 【来源】0.18.1 已有 `dr_grpo`、bool `scale_rewards`、colocate（[grpo_config v0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_config.py)）；版本配对属【推断】 |
| LoRA 位置/秩 | q,v r=8（540,672） | gate/up/down r=2 + q/k/v/o r=1，用 `rank_pattern` 设定，**964,608** 参数 | 【来源】RL 中 MLP-only 优于 attention-only，rank 1 已够（[Thinking Machines](https://thinkingmachines.ai/blog/lora/)）；具体分配属【推断】 |
| LoRA alpha / LR | lr 2e-5 | `lora_alpha=32`；GRPO lr 1e-5（扫描 5e-6/1e-5/3e-5），常数 LR，短 warmup | 【来源】alpha=32 固定，LoRA LR ≈ 10× full-FT LR（[Thinking Machines](https://thinkingmachines.ai/blog/lora/)）；数值属【推断】 |
| SFT 热启动 | 无 | 在约 1,500 道训练题上做 1–2 epoch，lr ≈ 1e-4，然后**沿用同一个 adapter** 进入 GRPO | 【推断】，综合 [2501.17161](https://arxiv.org/abs/2501.17161)、[2505.24273](https://arxiv.org/html/2505.24273v1)；反面证据见 [2506.13404](https://arxiv.org/html/2506.13404v3) |
| 轨迹格式 | 无约定 | 只写数字、每行一个运算：`76*90 = 6840` / `76*2 = 152` / `6840 + 152 = 6992` / `6992 - 36 = 6956` / `FINAL: 6956` | 【来源】压缩 CoT 不掉点（[2505.04955](https://arxiv.org/html/2505.04955)）；token 数为实测，约 60 |
| 生成长度 | 64 | `max_completion_length=128`，`mask_truncated_completions=False` | 【推断】与推理上限一致，截断即真实失败 |
| G / 温度 | 4 / 0.9 | **G=8**（显存允许则 16）/ 1.0 | 【来源】小模型方案多用 G=8–16，0.5B 上温度 1.0 优于 0.8（[SimpleRL-Zoo](https://arxiv.org/html/2503.18892)） |
| KL | beta 0.02 | `beta=0.0` | 【来源】DAPO、Dr. GRPO 与 TRL ≥0.19 默认（[TRL v0.19.0](https://github.com/huggingface/trl/releases/tag/v0.19.0)） |
| Loss / 优势归一化 | bnpo + std 缩放 | `loss_type="dr_grpo"`，`scale_rewards=False` | 【来源】[Dr. GRPO](https://arxiv.org/html/2503.20783) |
| 奖励 | 1 / 0.1 / 0 | 精确整数匹配 1/0。SFT 之后格式已稳定，不再给 0.1 格式分 | 【来源】正确性奖励为主（[SimpleRL-Zoo](https://arxiv.org/html/2503.18892v3)）；去掉 0.1 属【推断】 |
| 数据与课程 | 1,800 道均匀采样 | 留出 300 道分层验证集。对其余题在 T=1 下采样 16 次估计通过率 p。去掉 p=1 的题，但保留约 10% 作回放；0.1≤p≤0.9 的题复制 2 份；每约 100 步重估一次 | 【来源】去掉零方差组是 DAPO 的最大单项增益（[DAPO](https://arxiv.org/html/2503.14476)），按 p≈0.5 选题有效（[2504.03380](https://arxiv.org/html/2504.03380v2)）；离线实现属【推断】 |
| 步数 | 150 | 每步 32 题 × G=8，共 200–500 步（4–10 个 epoch）。按验证集 greedy 准确率选 checkpoint | 【推断】，参考 [1-shot RLVR](https://arxiv.org/html/2504.20571) 的过拟合观察 |
| 吞吐 | HF generate | `use_vllm=True, vllm_mode="colocate"`，用 `accelerate launch` 启动，`num_iterations=1` | 【来源】[TRL v0.18.0](https://github.com/huggingface/trl/releases/tag/v0.18.0)、[No GPU left behind](https://huggingface.co/blog/vllm-colocate) |

对应的最小代码改动如下（【推断】，未在本任务上跑过）：

```python
LoraConfig(r=2, lora_alpha=32, lora_dropout=0.0, bias="none",
           target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
           rank_pattern={"q_proj":1,"k_proj":1,"v_proj":1,"o_proj":1})   # 964,608；用 print_trainable_parameters() 核对
GRPOConfig(num_generations=8, temperature=1.0, beta=0.0, learning_rate=1e-5,
           loss_type="dr_grpo", scale_rewards=False, max_completion_length=128, max_prompt_length=192,
           per_device_train_batch_size=64, gradient_accumulation_steps=4,      # 256 条 completion = 32 题/步
           use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.35, bf16=True)
```

## GRPO 算法：信号密度比 loss 变体更重要

DAPO 在 Qwen2.5-32B 上做了逐项消融。最大的单项增益来自 **dynamic sampling，AIME24 从 42 提到 50**。dynamic sampling 的做法是丢弃组内全对或全错的题，再补采样。clip-higher、token-level loss 和超长惩罚各只带来 1–6 分 ([DAPO](https://arxiv.org/html/2503.14476))。这个排序对本任务很关键。组内奖励全相同时，组归一化优势为 0，这组题不产生学习信号 ([arXiv 2602.14338](https://arxiv.org/pdf/2602.14338))。设单题通过率为 p，一组含混合结果的概率是 1−p^G−(1−p)^G。按这个公式算，**p=0.9 时，G=4 只有 34% 的组有梯度，G=8 有 57%，G=16 有 82%**【推断，公式见 [2605.07114](https://arxiv.org/pdf/2605.07114)】。Qwen2.5-0.5B-Instruct 的 GRPO 实测也出现了同样的现象：G=4 时约第 40 步学习停滞，`reward_std` 跌到 0.03–0.1，因为组内要么全对、要么全错 ([voirlabs/grpo-small-reasoner](https://github.com/voirlabs/grpo-small-reasoner))。

但 TRL 的同步 GRPOTrainer **不支持 dynamic sampling**。即使到最新的 v1.19.0 也只有 AsyncGRPOTrainer 会丢弃零优势组，而且只丢弃、不补采样 ([TRL Paper Index](https://huggingface.co/docs/trl/main/en/paper_index)；[TRL v1.17.0](https://github.com/huggingface/trl/releases/tag/v1.17.0))。因此，主线的替代做法是：提高 G，再按离线测得的通过率筛选和加权题目。训练中盯住 `frac_reward_zero_std` 这个日志项 ([TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer))。另一个思路是 2-GRPO 的结果：**G=2 能保留 G=16 时 97.6% 的效果，只用约 21% 的训练时间** ([arXiv 2510.00977](https://arxiv.org/abs/2510.00977))。不过那里的题目难度分布与本任务不同。本任务中简单题的 p 接近 1，小 G 会进一步放大零梯度问题，所以本报告仍建议 G≥8【推断】。

loss 归一化方面，**Dr. GRPO** 指出 GRPO 有两种偏差 ([Dr. GRPO](https://arxiv.org/html/2503.20783))。一是 1/|o| 带来的长度偏差，二是除以组内 std 带来的难度偏差。后者会放大"几乎全对"和"几乎全错"的题。starter 的 0.1 格式分会把第二种偏差变成实际问题：{0.1, 0.1, 0.1, 0} 这样的组经 std 缩放后得到满幅更新，模型因此去学格式，而不是学正确性【推断】。TRL 0.18.1 已经提供 `loss_type="dr_grpo"` 和 bool 类型的 `scale_rewards=False` ([grpo_config v0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_config.py))。Lite PPO 的组均值 + batch std 方案（`scale_rewards="batch"` 配合 `loss_type="dapo"`）需要 TRL ≥0.22。v0.23.0 又修过一次 `scale_rewards` 的 bug ([v0.22.0](https://github.com/huggingface/trl/releases/tag/v0.22.0)；[v0.23.0](https://github.com/huggingface/trl/releases/tag/v0.23.0))，所以 Lite PPO 只作为备选。

有几个常见技巧在本设置下作用很小或为零。第一，`num_iterations=1`（μ=1）时，clip 退化为原始目标，`epsilon_high` 和 GSPO 的序列级比率**都不起作用** ([TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer))；只有开启 μ>1 来复用 rollout 时才值得加 `epsilon_high=0.28`。第二，回答不超过 128 token 时，超长惩罚和长度偏差的影响有限。第三，KL：DAPO、Dr. GRPO 都不用 KL，SimpleRL-Zoo 在 0.5B 上只用 1e-4 ([SimpleRL-Zoo](https://arxiv.org/html/2503.18892))，而 `beta=0` 时 TRL 不再加载参考模型 ([TRL v0.16.0](https://github.com/huggingface/trl/releases/tag/v0.16.0))。另有一个专属于本配方的理由：PEFT 模型的参考策略是"关掉 adapter 的基座"。如果 SFT 后沿用同一个 adapter 并保留 beta>0，KL 项会把策略拉回 SFT 之前的 Instruct 模型，抵消热启动的效果【推断，基于 TRL 对 PEFT 参考模型的处理】。

关于这个规模能涨多少：在 Qwen2.5-0.5B-Instruct 上，纯 GRPO 把 **GSM8K 从 45.5 提到 54.0**，而且 Instruct+RL 优于 Base+RL ([arXiv 2506.13404](https://arxiv.org/html/2506.13404v2))。在相近的 0.5B-Instruct 算术作业上，有人用 LoRA GRPO 从 30% 提到 68%，但用了 8.8M 参数和 512 token ([llm-lu2](https://github.com/ai-vaibhavv/llm-lu2))。这些都是参考点，不能作为本任务的预期分数。

## LoRA 设计：预算应花在 MLP，而不是 q/v 的高秩

Thinking Machines 的 "LoRA Without Regret" 给出三条与本任务直接相关的结论 ([Thinking Machines](https://thinkingmachines.ai/blog/lora/))。第一，在 policy-gradient RL 中，**LoRA 即使用 rank 1 也能达到 full FT 的效果**，原因是 RL 每个 episode 只提供约 O(1) bit 信息。第二，**attention-only LoRA 不如 MLP-only**，而 MLP+attention ≈ MLP-only。第三，最优 LoRA LR 约为 full-FT LR 的 10 倍（拟合值 9.8×，少于 100 步的短训练约 15×），并采用 alpha=32 固定、1/r 缩放，这样最优 LR 基本不随 rank 变化。starter 只在 q/v 上加 LoRA，恰好是这篇文章警告的配置。RL 的更新本身也支持"全层均匀覆盖"：RL 只更新约 5–30% 的参数，但这些稀疏更新分布在几乎所有矩阵上，且接近满秩 ([arXiv 2505.11711](https://arxiv.org/abs/2505.11711))。按梯度重要性给各层分配不同 rank，在 GRPO 下反而更差（70.0% vs 均匀分配 74.5%，单 seed）([arXiv 2605.07366](https://arxiv.org/abs/2605.07366))。

但"rank 1 足够"也有反面证据。在 1.5B 模型的 RLVR PEFT 基准中，**r=1 的结果与基座相同（40.5），r=16 才到 43.9** ([arXiv 2512.23165](https://arxiv.org/html/2512.23165v2))。不过该实验没有按 rank 重调 LR。TinyLoRA 用 13 个参数就让 7B 模型的 GSM8K 提升，但它同时指出"**低参数适配在大模型上更有效**"，而且 SFT 大约需要 1M 参数才好用 ([arXiv 2602.04118](https://arxiv.org/html/2602.04118v1))。0.5B 模型远小于所有被测模型，本配方又包含 SFT 热启动，所以**应该用满预算，而不是追求极小参数**【推断】。

在 Qwen2.5-0.5B 上（24 层，hidden 896，intermediate 4864，KV 输出维度 128，[config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)），每层每单位 rank 的 LoRA 参数如下：7 个线性层合计 22,912，MLP 三个层合计 17,280，q/k/v/o 合计 5,632。由此得到几个满足 1M 上限的候选：all-linear r=1 为 549,888；MLP r=2 为 829,440；**MLP r=2 + qkvo r=1 为 964,608**；all-linear r=1 + DoRA 为 854,016。all-linear r=2（1,099,776）超限。这些数字由笔记中的脚本计算，并与 starter 的 540,672 对上。

LoRA 变体方面，唯一的 RLVR 专项基准结果是：**DoRA 46.6 > full FT 44.9 > LoRA+ 43.9 > LoRA 42.5 ≈ rsLoRA 42.3**，而 **PiSSA 0.2、MiLoRA 18.0 崩溃** ([arXiv 2512.23165](https://arxiv.org/html/2512.23165v2))。PiSSA 和 MiLoRA 的崩溃与"RLVR 更新落在非主成分方向"这一发现一致 ([arXiv 2511.08567](https://www.arxiv.org/pdf/2511.08567))。因此，任何基于 SVD 主成分的初始化都应避免。主线选普通 LoRA，DoRA 作为 P2 消融，原因有两个：DoRA 有额外训练开销，而 DoRA 与 vLLM colocate 的 merge/unmerge 权重同步未经验证【推断】。

## 轨迹与 SFT：约 60 token 的数字轨迹，配一次轻量热启动

格式证据比较集中。多位数乘法需要显式 CoT。只保留数字和符号的**压缩 CoT 准确率不降，甚至高于完整 CoT**：中间结果比语义完整更重要 ([arXiv 2505.04955](https://arxiv.org/html/2505.04955))。同一篇论文还发现，把两个相邻步骤合并，会让单步计算量升到最多 3 倍，大数上的准确率因此跌到接近 0。这支持"每行只做一个有界运算"。在 Qwen2.5-0.5B-Instruct 的 GRPO 实验里，24 个三步错题中有 14 个把计算挤在一行；42 个正确答案中只有 5 个这样做 ([voirlabs](https://github.com/voirlabs/grpo-small-reasoner))。显式写出 running sum，也对应"乘法为何难学"一文中让模型学会乘法的辅助信号 ([arXiv 2510.00184](https://arxiv.org/abs/2510.00184))。

用真实的 Qwen2.5 tokenizer 实测（笔记中标为 [measured]）：每个数字单独成一个 token，可见 [tokenizer.json](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/tokenizer.json) 的 `\p{N}` 预切分规则。对最难的 `76 * 92 - 36` 这类题：**逐行轨迹约 60 token**；四个部分积约 78 token；逐位进位约 114 token。114 token 离 128 上限太近，所以不用逐位进位格式。逐行轨迹在 starter 的 64 token 上限下几乎没有余量，在 128 下则绰绰有余。还有一个低成本加强版：先写 `76*9 = 684`，再写 `76*90 = 6840`，约多 8 token，作为 A/B 对比项【推断】。数字倒序（LEFT/RevOrder）的证据只来自从零训练或全量微调，而且 `FINAL:` 必须按正常顺序书写，所以不采用 ([arXiv 2403.05845](https://arxiv.org/html/2403.05845v1))。

SFT 热启动的证据有正有反，需要分开看。**反面**：在 0.5B 研究中，Instruct + SFT（4 epoch，GSM8K 自由文本解答）+ GRPO 只有 45.5，不如纯 GRPO 的 54.0；Base+SFT+RL 直接崩溃 ([arXiv 2506.13404v3](https://arxiv.org/html/2506.13404v3))。SimpleRL-Zoo 也发现，超过 20 步的通用 SFT 会明显压低后续 RL 的潜力 ([SimpleRL-Zoo](https://arxiv.org/html/2503.18892v3))。**正面**：SFT 能"稳定输出格式，使后续 RL 获得收益" ([arXiv 2501.17161](https://arxiv.org/abs/2501.17161))。在 3B Countdown 上，RL 对 SFT 轨迹是否正确不敏感，但**题目与答案错配的数据会让 RL 完全失败（0.0%）**，说明结构和内部一致性才是关键 ([arXiv 2505.24273](https://arxiv.org/html/2505.24273v1))。本任务的 SFT 目标由程序生成，确定、正确、只有一种过程，更接近正面证据的条件。所以推荐轻量热启动：**1–2 epoch，并留出验证集早停**【推断】。在 0.5B 模型上，格式本身就是一大块收益。在一次 GRPO 中，37 分总涨幅里约 15 分来自格式，格式奖励约 20 步就饱和 ([voirlabs](https://github.com/voirlabs/grpo-small-reasoner))。另一个 q/v r=8 的 LoRA SFT 在 `(a+b)*c` 上做到 99% 准确率 ([Jeet1922](https://github.com/Jeet1922/lora-sft-arithmetic))。基线方面，**Qwen2.5-0.5B-Instruct 直接作答（不写 CoT）的乘法准确率只有 55.0%**，对象是所有因数 ≤99 的乘积，而且连 `1*1` 都会出错 ([arXiv 2601.15714](https://arxiv.org/html/2601.15714))。严格的两位数 × 两位数子集只会更低，这正是轨迹格式要解决的问题。

SFT 的主要风险是在 1,800 题上记住答案。记住之后，GRPO 组在训练题上全对，梯度为零。停止条件定为：**训练集 greedy 准确率已经很高，但 T=1 下采样的 pass@1 明显低于 100%** 时停【推断】。沿用同一个 adapter，可以避免两个 adapter 同时训练、双倍占用 1M 预算。没有找到"沿用 SFT adapter"与"merge 后新开 adapter"的对比研究。

## 奖励、课程与数据：只奖励可验证的整数匹配，按通过率选题

在干净的合成算术（RandomCalculation）上，**只有正确奖励能让模型越过它原有的 Max@16 上限**；随机奖励和错误奖励在 10 步题上没有收益 ([arXiv 2507.10532](https://arxiv.org/html/2507.10532v3))。另一方面，Qwen2.5-Math-7B 用随机奖励也能在 MATH500 上涨 21.4 分，原因是 GRPO 的 clipping 偏差放大了预训练偏好的行为 ([Spurious Rewards](https://arxiv.org/abs/2506.10947))。在 Qwen2.5-Math-1.5B 上，**只奖励可解析格式就把 MATH500 提到 65.0，而单样本正确性奖励到 73.6** ([1-shot RLVR](https://arxiv.org/html/2504.20571))。这两组结果说明，**format-only 和 random-reward 对照不能省**：否则无法区分"学会了算术"和"只是修好了格式、或者被随机奖励推着走"。

稠密奖励都伴随可被钻空子的地方。把过程奖励直接加进 GRPO，会导致模型靠啰嗦刷分，准确率反而崩溃。PAPO 的修正是：过程分只在正确回答之间归一化 ([arXiv 2603.26535](https://arxiv.org/abs/2603.26535))。PURE 用 min 形式代替求和来分配信用 ([arXiv 2504.15275](https://arxiv.org/html/2504.15275v3))。所以主线只用 1/0 的精确匹配。本任务有一个难以被钻空子的过程信号：用 Python 校验输出里每一个 `x op y = z`。它可以作为 P3 消融，前提是三条约束：只在最终答案正确时生效、取比例而不是求和、计数不超过 3 条【推断】。SimpleRL-Zoo 发现，僵硬的格式奖励会损害探索，默认只用正确性奖励 ([SimpleRL-Zoo](https://arxiv.org/html/2503.18892v3))。

题目选择方面，按 p≈0.5 筛题（带宽 0.25–0.75）在 5 个数学基准上平均比原始 GRPO 高约 4 分，且梯度更新少于一半 ([arXiv 2504.03380](https://arxiv.org/html/2504.03380v2))。AdaRFT 的自适应目标难度在 1.5B 上也带来稳定的小幅收益 ([AdaRFT](https://arxiv.org/html/2504.05520))。SimpleRL-Zoo 发现，数据难度必须匹配模型：Qwen-2.5-7B 在过易的数据上会变差 ([SimpleRL-Zoo](https://arxiv.org/html/2503.18892v3))。这也是 RL 收益只出现在"能力边缘"的论点 ([arXiv 2512.07783](https://arxiv.org/abs/2512.07783))。给定的 easy/medium/hard 标签未必与 0.5B 模型实际觉得的难度一致，所以应按测得的 p 加权，而不是按标签排序【推断】。题目规则禁止额外生成新题，但复制已有题目来调整采样权重，不算生成新题【推断，需对照课程规则确认】。

数据量本身不是瓶颈。RLVR 可以承受大量重复：单个样本重复约 1,500 步，测试准确率仍在提升。但 **1.2k 样本的那次训练，测试准确率在训练准确率收敛之前就开始下降** ([1-shot RLVR](https://arxiv.org/html/2504.20571))。在 1,800 题的规模上，必须留出验证集并早停。

## 代码与吞吐：TRL 0.18.1 已有 vLLM colocate，不必换框架

TRL 的文档明确说，在线方法的瓶颈在用模型自带的 `generate` 生成，而 vLLM 快得多 ([TRL vLLM integration](https://huggingface.co/docs/trl/main/en/vllm_integration))。**colocate 模式在 v0.18.0 就已加入** ([TRL v0.18.0](https://github.com/huggingface/trl/releases/tag/v0.18.0))。读 v0.18.1 源码可知，PEFT 模型的权重同步流程是：先 `merge_adapter()`，再 `load_weights`，最后 `unmerge_adapter()`。vLLM 的 `max_num_seqs` 等于 `per_device_train_batch_size × gradient_accumulation_steps`；`max_model_len` 等于 `max_prompt_length + max_completion_length` ([grpo_trainer.py v0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_trainer.py))。所以要增大 vLLM 的并发，必须同时增大训练 batch。`max_prompt_length` 也要设成实际上限，不要留 `None`。colocate 必须用 `accelerate launch` 或 `torchrun` 启动；直接用 `python` 启动会缺 `RANK`/`LOCAL_RANK` ([HF blog comments](https://huggingface.co/blog/vllm-colocate))。公开的加速数据（1.35–1.73×）是 colocate 与 server 模式的对比，**没有 0.5B 单卡 colocate 对比 HF generate 的实测数据**。上线后要自己记录每分钟步数。

如果 0.18.1 + vLLM 的版本组合装不上，退路按顺序是：Unsloth `fast_inference=True`（单卡 LoRA GRPO 的主要目标场景，[Unsloth](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl.md)）；升级到 TRL 1.x，配 vLLM 0.23–0.34，但默认的 loss、KL 和 IS 校正都会变，需要重新锁定；或者保留 HF generate，加大 `generation_batch_size`。verl、OpenRLHF、simpleRL-zoo、understand-r1-zero 等框架以多卡、全量微调为主，只借鉴它们的方案，不迁移代码。TinyZero 特别提醒，**Qwen2.5-0.5B base 学不会 Countdown 推理** ([TinyZero](https://github.com/Jiayi-Pan/TinyZero))。但本任务用的是 Instruct 模型，答案很短，llm-lu2 的结果也说明这条路可行 ([llm-lu2](https://github.com/ai-vaibhavv/llm-lu2))。

## 按优先级排列的实验计划

整个计划都是【推断】。所有实验共用同一个分层留出验证集，300 题，easy/medium/hard 各 100。评测协议与测试完全一致：greedy、128 token、严格解析 `FINAL: <int>`，并按难度分别报告。在 300 题、准确率约 70% 时，单次估计的标准误约 ±2.6pp。比较两个配置时，应在同一批题上做配对检验（McNemar），不要只比总分。

| 优先级 | 实验 | 唯一变量 | 判定 / 用途 |
|---|---|---|---|
| P0 | E0 基线 | 原始 Instruct zero-shot（严格与宽松两种解析），加 starter 配方复现 | 把格式损失和算术损失分开；作为对比锚点 |
| P0 | E1 通过率画像 | Instruct 与 SFT 后模型，各在 T=1 下每题采样 16 次 | 估计零方差组的比例，决定 G 和筛题阈值 |
| P0 | E2 SFT-only | 只做热启动，1 epoch 与 2 epoch 对比 | 看格式是否到约 100%；SFT 本身贡献多少 |
| P0 | E3 主线 | SFT → GRPO，用上表全部设定 | 主候选提交 |
| P0 | E4a format-only 对照 | 与 E3 相同，奖励改为"输出合法 FINAL 行即得 1" | E3 必须显著高于它，才说明奖励在教算术 |
| P0 | E4b random-reward 对照 | 与 E3 相同，奖励改为与内容无关的 Bernoulli(0.5) | 排除 spurious-reward 效应 |
| P1 | E5 受控变量：LoRA 放置 | q,v r=8（starter）vs all-linear r=1 vs MLP r=2 + attn r=1；其余全部固定 | 检验"MLP 更重要"在 0.5B 上是否成立 |
| P1 | E6 RL-only vs SFT→RL | 去掉热启动，同时恢复 0.1 格式分 | 检验 0.5B 上 SFT→RL 的负面结果是否会出现 |
| P1 | E7 信号密度 | G=4/8/16，固定每步的 completion 总数；在 G=8 下比较筛题加权与均匀采样 | 观察 `frac_reward_zero_std` 与验证准确率 |
| P1 | E8 LR 扫描 | 5e-6 / 1e-5 / 3e-5（alpha=32） | RLVR PEFT 基准称 LR 与 PEFT 方法选择同等关键（[2512.23165](https://arxiv.org/html/2512.23165v2)）；alpha=32 下 0.5B 的最优 LR 未知 |
| P2 | E9 轨迹 A/B | 加不加 `76*9 = 684` 子步骤；hard 题的错误归类 | 判断错误集中在乘法还是加法 |
| P2 | E10 loss | `dr_grpo` vs `bnpo`（0.18.1 默认）；可选升级后测 `dapo`+`batch` | 预期差异小；只有在 P1 完成后才跑 |
| P2 | E11 DoRA | all-linear r=1 + DoRA（854,016）vs E3 | 需先验证 colocate 的 merge 是否正确 |
| P3 | E12 过程奖励 | 只在答案正确时生效的逐式校验分，权重 ≤0.2 | 防 hacking：检查平均行数是否异常增长 |
| P3 | E13 多 seed 与最终重训 | 前 2 个配置各跑 3 个 seed；可选：用固定步数在全部 1,800 题上重训 | 估计方差；决定最终提交 |

## 风险与未知

最大的未知是**证据迁移**。所有 loss 变体、LoRA 秩与放置、课程方法的消融，都来自 1.5B–32B 模型和长 CoT。没有任何来源在 0.5B-Instruct、≤128 token、纯整数算术上做过受控对比；最接近的 0.5B 研究只覆盖 GSM8K/MATH ([arXiv 2506.13404](https://arxiv.org/html/2506.13404v2))。其次，**SFT→GRPO 在 0.5B 上有明确的负面先例** ([arXiv 2506.13404v3](https://arxiv.org/html/2506.13404v3))。本报告认为确定性轨迹能避开这个问题，但这一判断只靠 E6 验证。第三，**熵坍缩与 greedy 推理的张力**。熵在 RL 早期会急剧下降，性能也随之触顶 ([arXiv 2505.22617](https://arxiv.org/abs/2505.22617))。高温训练出的模型在 greedy 解码下容易重复 ([SimpleRL-Zoo](https://arxiv.org/html/2503.18892))。所以要同时监控熵、`frac_reward_zero_std`，以及验证集输出的平均长度。

工程上的未知有三项。第一，没有验证过 TRL 0.18.1 + transformers 4.52.4 + 哪个 vLLM 版本能干净配合，只有一条评论报告 vllm 0.8.5 可用 ([HF blog comments](https://huggingface.co/blog/vllm-colocate))。第二，没有验证 DoRA 和 `rank_pattern` 在 colocate 同步路径下的行为。第三，没有确认 TRL 0.2x 的 `top_entropy_quantile`/`entropy_coef` 是否兼容 PEFT。规则上也有三项需要对照课程文档确认：评测时的 prompt 模板是否固定（Dr. GRPO 显示模板对小模型影响很大，[Dr. GRPO](https://arxiv.org/html/2503.20783)）；按通过率复制训练题是否算"生成额外题目"；负整数答案的解析格式。最后，所有社区仓库的 0.5B 数字（llm-lu2、voirlabs、Jeet1922）都是单 seed、未经审阅的结果，只能作为方向参考。

## 结论

这个任务的上限主要由两件事决定：**每一步有多少题能产生梯度**，以及**每一行轨迹的运算量是否在 0.5B 能可靠完成的范围内**。用哪个 GRPO 变体是次要问题。这也解释了为什么 2025 年的大部分算法创新在这里作用有限：clip-higher、GSPO、超长惩罚针对的是长 CoT 或 off-policy 训练，而本任务是短回答、on-policy、样本固定的场景。真正可迁移的是 DAPO 里"丢弃零方差组"的思路，以及 LoRA Without Regret 里"覆盖 MLP"的结论。

方法论上，format-only 和 random-reward 两个对照不只是作业要求，也是唯一能证明 GRPO 在教算术、而不只是修格式的手段。0.5B 模型的收益中，格式占了很大一块。建议先完成 P0 的六个实验，用 E1 的通过率画像决定 G 和筛题阈值，再决定 P1 中哪些消融值得花 GPU 时间。
