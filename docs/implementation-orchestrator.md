# Orchestrator 决策记录（只追加，不改写旧条目）

格式：每条写 背景 / 选项 / 选择 / 理由 / 未选或暂缓的原因。被推翻的决策不删，新增一条写"推翻 Dxx"。
Codex 的决策记录在 `docs/implementation-codex.md`，由 Codex 维护，我负责审核。

---

## D01 2026-12-03 规则解释口径
- 背景：PDF 对"Python 生成 SFT 推理轨迹""reward 校验中间步骤"没有明说。
- 选项：A 保守，问 TA 后再用；B 按主人裁定，未明确禁止即可用。
- 选择：B。
- 理由：主人明确裁定"没禁止的都可以用，保证结果最好"。
- 保留的红线：不生成新题；不在 val/test 上训练；推理只用单次 greedy、≤128 token、固定 prompt 和 parser；可训练参数 ≤1M。

## D02 2026-12-03 调研方式
- 选项：A 我自己搜；B 按子目标拆 5 个并行子智能体（GRPO 算法、LoRA、轨迹格式与 SFT、奖励与课程、开源项目与吞吐），再由 1 个子智能体汇总。
- 选择：B。
- 理由：子目标彼此独立，可以并行；每个子智能体只拿到自己那块上下文，结论更集中。
- 产物：`reports/小模型 GRPO 算术推理调研.md`，笔记在 `research_notes/`。

## D03 2026-12-03 主线配方（采纳调研结论，待实验验证）
- 选择：SFT 热启动（数字轨迹）→ GRPO；LoRA 用 MLP r=2 + qkvo r=1（964,608 参数）；G=8、温度 1.0、beta=0、`dr_grpo`、`scale_rewards=False`；奖励只看最终答案对错；生成长度 128；按通过率 p 筛选和加权题目。
- 理由：零方差组是主要瓶颈（DAPO 消融里最大的单项增益）；RL 中 MLP 比 attention 更重要（LoRA Without Regret）；0.5B 直接算 2 位×2 位乘法准确率低于 55%，需要短轨迹。
- 暂缓：DoRA（colocate 下的 merge 未验证）、过程奖励（有被钻空子的风险）、GSPO / clip-higher（num_iterations=1 时不起作用）、升级 TRL 1.x（默认值变化，有风险）。
- 风险：0.5B 上 SFT→RL 有负面先例（2506.13404），用对照实验 E6 检验。

## D04 2026-12-03 执行分工
- 选项：A 多开 bot；B 一个 bot 加 Codex worker，worker 内部用子智能体。
- 选择：B。
- 理由：只有一个目标和一份状态，多个 bot 会让状态分散，还会争用同一个文件夹；并行需要的隔离用 git worktree 解决。
- Codex 模型：`gpt-6.2-astra`（主人指定）。

## D05 2026-12-03 验证集用法
- 选项：A 从 train 再切 300 题当验证集；B 直接用官方 `validation.csv`。
- 选择：B。
- 理由：官方 val 就是给评估和选超参用的；从 train 切出去会让训练题少 17%。
- 注意：训练不能碰 val；选 checkpoint 只用 val。

## D06 2026-12-03 公开仓库的隐私处理
- 选择：仓库去掉 NetID 和个人路径，改成环境变量；不提交 `project2.pdf`。
- 理由：仓库是公开的；PDF 是课程材料。

## D07 2026-12-03 算力与访问方式
- 选择：HPC 优先（A100 40GB 为主，L4 备用），本机 RTX 5060 8GB 只做冒烟测试，Colab 备用。
- 事实：本机直连 OOD 返回 http 000，必须先连 NYU VPN；登录需要主人完成 Duo。
- 方式：gstack browse 浏览器，主人登录（handoff），之后由我和 Codex 在同一会话里操作 OOD。

## D08 2026-12-03 OOD 浏览器改用 Orca 内置浏览器（修正 D07 的"方式"）
- 背景：gstack browse 的 headless 访问 OOD 时崩溃；handoff 的可见窗口在本机没有弹出（主人确认）。
- 选项：A 继续排查 gstack 的 headed 模式；B 从主人的 Chrome 导入 cookie；C 用 Orca 内置浏览器（Project2 工作区里的标签页）。
- 选择：C。
- 理由：主人在 Orca 里能直接看到这个标签页；Orca 默认 profile 里已有有效的 OOD 会话，打开就是 Dashboard（Logged in as 本人）；Project2 工作区里的 Codex worker 能用同一个标签页（`--page` 用 browserPageId）。
- 未选：A 排查成本不确定；B 在 Windows 上 Chrome 的 cookie 加密可能导入失败。
- 偏离说明：全局 CLAUDE.md 要求网页浏览用 gstack browse；这里 gstack 无法完成交互式登录，所以只有 OOD 用 Orca 浏览器。

## D09 2026-12-03 阶段 A 验收结论
- 通过：公开仓库 f8004ae，NetID/密钥扫描为空，40 个 CPU 测试通过，参数量实测 540,672（starter）/ 964,608（主线），1,800 条轨迹 14–62 token，本机冒烟跑通（30 题：base 13、SFT 13、SFT+GRPO 16）。
- 必须修：推理用了 repetition_penalty=1.1。选项：A 保留；B 改回 1.0 纯 greedy。选 B。理由：规则写的是 greedy；而且 FINAL 行要复制上一行的数字、答案常有重复数字，惩罚重复 token 会直接伤正确率。可以作为单独记录的消融实验，不能进提交路径。
- 应修：乘数个位为 0 时轨迹多出 `*0`、`+0` 两行无用步骤，删掉。
- 接受偏离 C01：Codex 在同一目录按文件分工并行，没用 worktree。原因：当时目录还不是 git 仓库；它已集成并全量测试。以后的并行实验用独立 run 目录或 worktree。
- 冒烟里 SFT 后 easy 从 8/9 掉到 1/9：查了轨迹，easy 的目标就是单行，问题出在只训练 5 步（模型把 hard 的拆分模式套到了 easy 上），不是生成器 bug。P0 里重点看 SFT-only 的 easy 准确率。

## D10 2026-12-03 决策记录的维护方式
- 背景：主人要求两份 implementation 记录持续维护。
- 选项：A 每个阶段结束时补记；B 决策当下就追加，和对应改动一起提交。
- 选择：B。
- 理由：事后补记会丢掉当时考虑过的选项和放弃的理由；和改动一起提交，才能按 commit 追溯。
- 执行：我在每次验收、审查发现、计划变更、派任务时追加 D 条目；每份 worker spec 都写入这条要求；验收 worker 时连同它的记录一起审。
