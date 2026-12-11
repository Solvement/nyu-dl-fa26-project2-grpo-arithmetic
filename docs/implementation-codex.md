# Codex implementation decisions

Append new entries in chronological order. A changed decision gets a new ID referencing the entry it supersedes.

## C01 · 2026-12-03 · Parallel implementation

- **Background.** Independent modules had to be built before one GPU smoke test.
- **Options.** Separate Git worktrees or scoped ownership in one checkout.
- **Choice.** Four Orca workers owned training, data/rewards, inference, and HPC. The integrating worker owned configs, smoke results, plots, tests and publication.
- **Reasons.** The dispatch started in an uninitialized Git folder. Sharing the checkout let each worker use the same data, model cache and module contracts immediately.
- **Rejected or deferred.** D04 favors Git worktrees for parallel isolation. This dispatch used file ownership instead. Integration reviewed the shared edits and ran every stage.

## C02 · 2026-12-03 · Entry points and reproducibility

- **Background.** Experiment settings must be repeatable for local GPU tests and Slurm.
- **Options.** Modify the starter, use separate scripts, or use a package with one CLI and inherited JSON configs.
- **Choice.** Preserve both starter scripts. Dispatch stages by config, apply explicit CLI overrides last, and archive resolved config, seed, hash, GPU memory, wall time and logged metrics.
- **Reasons.** The same invocation serves both platforms. E4 inherits E3 settings and changes only its reward.
- **Rejected or deferred.** YAML would add another input representation. Large trainer checkpoints and environment caches stay outside version control.

## C03 · 2026-12-03 · Data split and trace supervision

- **Background.** SFT needs intermediate targets and the course restricts training inputs.
- **Options.** Use all provided train rows or hold back 300 additional training examples. For multiplication, use direct, partial-product or digit-carry traces.
- **Choice.** Use all 1,800 train rows with deterministic steps. Decompose two-digit multipliers into tens and units. Bind trace generation to a canonical train ID, expression and label, and check the Qwen token budget.
- **Reasons.** The supplied 300-row validation set already supports selection. Partial products provide supervision for the hard shape within 80 tokens.
- **Rejected or deferred.** Free-form traces would be harder to validate. Digit-carry traces would consume more of the 128-token budget. Follows D01 and D05.

## C04 · 2026-12-03 · LoRA and warm start

- **Background.** The project caps trainable parameters and requires separate SFT and GRPO effects.
- **Options.** Starter query/value rank 8, broad low-rank adapters, or a new adapter after merging the SFT adapter.
- **Choice.** Use MLP rank 2 plus attention rank 1 for the main 964,608-parameter adapter. SFTTrainer masks the prompt and supervises the trace plus EOS. Resume that same SFT adapter for GRPO; record one- and two-epoch SFT runs separately.
- **Reasons.** This implements D03, preserves frozen base weights and permits a direct SFT-to-GRPO comparison. Meta-device PEFT tests verify actual tensors for both shipped placements.
- **Rejected or deferred.** DoRA, alternative placements and a larger rank sweep are follow-up experiments. The checked-in main recipe uses the one-epoch adapter so all reward arms share a parent.

## C05 · 2026-12-03 · GRPO objective and controls

- **Background.** Reward shaping and formatting can obscure arithmetic improvement.
- **Options.** Starter GRPO, exact-match Dr. GRPO, format-only, random reward, or a process bonus.
- **Choice.** Main uses G=8, temperature 1, beta 0, no reward scaling and exact-match Dr. GRPO. Controls change only reward. Optional process credit, capped at 0.2, uses the correct fraction among the first three recognized equations after a correct final answer.
- **Reasons.** The native TRL trainer supplies sampled rewards, zero-variance group fraction and completion lengths. The controls isolate formatting and chance updates.
- **Rejected or deferred.** Keep process credit off in the main arm. E0 reproduces the starter's 64-token training rollouts and standard GRPO objective. Its primary validation uses the common 128-token protocol.

## C06 · 2026-12-03 · Pass-rate curriculum

- **Background.** Perfect groups consume rollout budget without reward contrast.
- **Options.** Uniform sampling, difficulty labels, offline stochastic pass rates or online reprofiling.
- **Choice.** E1 measures 16 train-only samples per question at T=1 for the base and selected SFT policy. E3/E4 use the same SFT profile, keep a seeded approximately 10% of p=1 rows, and double rows with 0.1 ≤ p ≤ 0.9.
- **Reasons.** An offline profile is auditable and reusable across reward controls. The reader validates ID coverage, expression identity and correct/k.
- **Rejected or deferred.** Online profile refresh changes the data distribution over time and would complicate the first controlled comparisons. Defer it until the fixed-profile P0 runs are measured.

## C07 · 2026-12-03 · Evaluation and backend parity

- **Background.** The grader may supply fresh questions and needs one reproducible inference script.
- **Options.** Use separate evaluation and submission programs, or one greedy predictor supporting both labeled and unlabeled CSVs.
- **Choice.** Use one predictor, the starter prompt/parser, one completion, matched token limits and explicit Qwen stop IDs and repetition penalty. HF is the reference. Optional Linux vLLM temporarily materializes merged LoRA inference weights for mixed ranks.
- **Reasons.** The same code generates CSVs and traces, then evaluates labels when provided. Prompt construction takes the expression alone.
- **Rejected or deferred.** Repeated samples belong only in the train profiler. Different hardware and kernels can break token-for-token identity even with matched decoding settings. Actual Linux parity is pending.

## C08 · 2026-12-03 · Smoke environment and evidence

- **Background.** The RTX 5060 needs native Blackwell kernels and the owner requested brief runs.
- **Options.** Local CUDA 12.8 environment, CPU fallback, or running the P0 budget locally.
- **Choice.** Use a project-local Python 3.11 venv and PyTorch 2.7.1+cu128. Test the first 30 validation rows, run five SFT and five GRPO steps at G=2, and evaluate the SFT-only and continued adapters on the same rows.
- **Reasons.** A real CUDA operation verified sm_120 support. The extra SFT evaluation separates contributions even in a smoke run.
- **Rejected or deferred.** Keep full P0 and Kaggle submission for later. The subset's difficulty mix and size limit conclusions.

## C09 · 2026-12-03 · HPC environment and scheduling

- **Background.** GPU nodes shut down after sustained low utilization and TRL colocate needs launcher rank variables.
- **Options.** Install on GPU vs prepare a CPU overlay. Use HF generation or colocated vLLM.
- **Choice.** Build wheels and prefetch the fixed checkpoint on CPU. A100 jobs use a read-only overlay and offline model loading. Use torchrun with TRL 0.18.1, vLLM 0.8.5 and CUDA 12.4 PyTorch 2.6.0 on the CUDA 12.6 image; L4 is a fallback.
- **Reasons.** CPU bootstrap avoids idle GPU time. Linux dependency resolution and local Bash dry-runs check package constraints and command construction. Tiered Slurm dependencies link training, profiles and evaluation.
- **Rejected or deferred.** Actual Slurm scheduling, GPU memory and vLLM kernel behavior require a cluster job. The dispatch expressly left VPN/Duo and HPC execution to the owner, consistent with the access boundary in D07.

## C10 · 2026-12-03 · Report artifacts and public repository

- **Background.** The owner needs a public reproducible codebase without personal identifiers.
- **Options.** Publish all intermediates, just the code, or code plus compact smoke evidence.
- **Choice.** Publish the code, supplied CSVs, research, sanitized HPC scripts, report notebook and small smoke outputs. Ignore the course PDF, environments, local run directories, and intermediate weights. Reserve final_adapter for a selected competition adapter.
- **Reasons.** Compact metrics and traces let readers verify the reported subset scores without rerunning training. The fixed run layout supports regeneration of plots.
- **Rejected or deferred.** The five-step local adapter is a pipeline check. Publishing it as a final competition model would misrepresent its role. Follows D06.

## C11 · 2026-12-03 · Linux package resolution and smoke evidence

- **Background.** The cluster and laptop use different CUDA wheels. C09 describes the CPU bootstrap as building wheels.
- **Options.** Compile vLLM locally or install the published version-matched wheel stack.
- **Choice.** The setup script installs published wheels with the project pins in the same dependency solve. It uses the v0 engine for TRL's driver-worker weight synchronization.
- **Reasons.** A Linux x86-64 Python 3.11 dependency solve retained torch 2.6.0, vLLM 0.8.5, xformers 0.0.29.post2, TRL 0.18.1 and Transformers 4.52.4. A local Slurm stand-in expanded the P0 commands, and a real laptop run and CPU suite verified the HF path.
- **Rejected or deferred.** Building GPU kernels from source is unnecessary for these published packages. Only the small smoke evidence directory is tracked, so a fresh checkout can regenerate figures while keeping local checkpoints private.

## C12 · 2026-12-03 · Read-only cluster path verification

- **Background.** The owner supplied an authenticated OOD tab after publication. A missing image or overlay template would block setup.
- **Options.** Rely on the inherited runbook or verify the named files in the existing Files app.
- **Choice.** Inspect only the directory listings and the unsubmitted Code Server form. Return to the signed-in dashboard.
- **Reasons.** Files showed the default image at `/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif`, the template at `/share/apps/overlay-fs-ext3/overlay-25GB-500K.ext3.gz`, and a scratch shortcut following `/scratch/$USER`. The same template directory listed `overlay-15GB-500K.ext3.gz` and `overlay-50G-10M.ext3.gz`.
- **Rejected or deferred.** The form exposes a free-text partition field. Partition availability, allocation and runtime validation still require a later cluster check. No session or job was launched.

## C13 · 2026-12-03 · Plain greedy decoding (reverses C07 on repetition penalty)

- **Background and options.** The owner reviewed Qwen's default 1.1 repetition penalty and asked for plain greedy inference.
- **Choice and reasons.** Both generation backends explicitly set 1.0. This leaves logits unchanged when the model repeats digits in the final answer. Both backend settings have regression coverage.
- **Deferred.** A penalty ablation would need a separate experiment. The Task A smoke evidence retains its historical settings.

## C14 · 2026-12-03 · Direct product for a multiple of ten

- **Background and options.** The partial-product trace added a zero term even when the tens product already gave the answer.
- **Choice and reasons.** Emit a single multiplication line for a zero units digit. For other two-digit multipliers keep both partial products. This shortens the SFT targets and preserves their arithmetic.
- **Rejected.** Training on zero terms would spend tokens on operations that add no information.

## C15 · 2026-12-03 · Include the orchestrator log

- **Background and options.** The owner's log was intentionally left untracked in Task A. The owner has now requested publication as supplied.
- **Choice and reasons.** Stage the existing file directly and verify its committed contents against the working copy. This preserves the owner's original decisions and their history.
- **Rejected.** No editorial changes or reformatting are needed.

## C16 · 2026-12-03 · Prepare the model on the allocated CPU node

- **Background and options.** The authenticated Code Server session has a zero-GPU allocation on `n2c48m24`. Its terminal runs inside the application container. The target CUDA image and overlay template are visible, but the terminal has no usable Singularity launcher or Slurm client.
- **Choice and reasons.** Clone in a fresh scratch directory, retain the decompressed overlay, and download the official model to the shared scratch cache using an isolated CPU-side Hub client. The CPU bootstrap exited at its explicit `singularity not found` check. Installation in the overlay and batch submission require the site's supported host shell.
- **Deferred.** GPU jobs wait for a working overlay. The standalone OOD terminal is outside the owner's requested workflow.

## C17 · 2026-12-03 · Matched smoke and validation-stage comparisons

- **Background and options.** Generation throughput and greedy inference parity need comparable measurements before choosing the rollout backend. The main arm and controls also need the same initial adapter and dataset.
- **Choice and reasons.** Use one allocation for the smoke, separate processes for each engine, five optimizer steps from the same SFT adapter and 50 paired validation predictions. Select the SFT warm start on all 300 validation rows, run the same profile and seed for the three GRPO reward arms, and evaluate steps 50, 100, 150 and 200. Ties go to the earliest checkpoint.
- **Rejected or deferred.** No reranking of completions or test-set selection. Use measured Slurm allocations for GPU-hours and keep scheduler steps separate from allocation totals.

## C18 · 2026-12-03 · Try the documented CPU Jupyter environment

- **Background and options.** Code Server could reach the public Hub and shared scratch. Its bootstrap stopped before package installation. The Jupyter launch form documents invoking Singularity from a kernel wrapper.
- **Choice and reasons.** Request a zero-GPU Jupyter session on the same partition and course account to check its terminal. Reuse the model already prefetched at revision `7ae557604adf67be50417f59c2c2f167def9a775`, with a 988,097,824-byte weights file.
- **Deferred.** A second model download and a GPU-based environment build would duplicate work or consume GPU time.

## C19 · 2026-12-03 · Preserve generation stop reasons for error review

- **Background and options.** An incomplete final line can result from an early model stop or the 128-token limit. Decoded text alone does not establish which one occurred.
- **Choice and reasons.** Store the backend's stop reason in each prediction trace. For Hugging Face use the generated token suffix, EOS IDs and actual limit. For vLLM record the completion's reported stop reason. Use these data for offline error review.
- **Rejected.** Estimating the token count from characters could mislabel a format error as truncation.

## C20 · 2026-12-03 · Use the Jupyter terminal for Slurm

- **Background and options.** The two OOD apps expose different terminals. Both CPU allocations can read the same scratch checkout and model cache.
- **Choice and reasons.** Use the Jupyter terminal on `n2c48m24`. It resolves `/opt/slurm/bin/sbatch`, `/opt/slurm/bin/squeue`, and `/usr/bin/singularity`. Resume the pinned bootstrap there against the existing overlay.
- **Rejected.** Installing a separate Slurm client inside Code Server would add configuration work. The site-provided Jupyter terminal already supplies these tools.

## C21 · 2026-12-03 · Gate the smoke allocation on successful CPU setup

- **Background and options.** The CPU bootstrap installs several large CUDA wheels. Launching the smoke during installation could mount an incomplete environment or leave an A100 idle.
- **Choice and reasons.** Submit once from Jupyter after the bootstrap exits successfully, with its Slurm receipt on scratch. Release the auxiliary Code Server CPU allocation after verifying the shared files from Jupyter.
- **Deferred.** P0 rollout submissions wait for measured smoke and parity results.

## C22 · 2026-12-03 · Start P0 after the recorded smoke outcome

- **Background and options.** Provisioning and GPU startup are asynchronous. Submitting the entire experiment graph before the smoke could repeat an environment failure across several allocations.
- **Choice and reasons.** A scratch-side CPU process waits for the smoke summary and checks that SFT and Hugging Face GRPO ran five steps and that greedy HF inference succeeded. It then starts the graph with colocated vLLM when its training stage succeeded, or HF on a recorded vLLM failure. All P0 validation uses HF greedy.
- **Rejected.** Waiting for a scheduler poll to trigger each dependency adds idle time. The gate reads scratch files and the launcher records the individual Slurm allocations.

## C23 · 2026-12-03 · Use the five daily Kaggle entries with validation-ranked GRPO candidates

- **Background and options.** The owner authorized live submissions and supplied the joined competition. Its Rules page specifies five submissions per team per day. The authenticated CLI also reported zero used and five remaining before the first upload.
- **Choice and reasons.** Re-evaluate eligible local GRPO adapters on all 300 validation rows under the updated plain-greedy protocol, then generate the official 600 test predictions with the same fixed decoder. Rank eligible checkpoints by validation accuracy and keep public scores for auditing only. Record the checkpoint, validation count, CSV digest and Kaggle reference. [Competition rules](https://www.kaggle.com/competitions/nyu-dl-f26-project-2/rules)
- **Deferred.** Use the existing authenticated OOD file interface to transfer HPC-generated candidates. The first eligible local adapter is already on this PC.

## C24 · 2026-12-03 · Reduce local inference batch size after CUDA OOM

- **Background and options.** The eight-question batch exhausted CUDA memory during the 300-row smoke-adapter validation on the 8 GB laptop. The incomplete run had no scored artifact.
- **Choice and reasons.** Retry full local validation and test generation sequentially with four questions per batch, with retries of two and one only on CUDA OOM. Keep the fixed template, single greedy completion, token cap and parser. Record the effective batch size in each run configuration.
- **Rejected.** Truncating responses or scoring a partial validation set would change the evaluation.

## C25 · 2026-12-03 · Evaluate additional HPC candidates in a separate checkout

- **Background and options.** The A100 smoke creates its own HF and colocated GRPO adapters. Its parity trial covers only 50 rows, while Kaggle candidates need comparable 300-row validation scores.
- **Choice and reasons.** Use a separate scratch checkout for submission inference to preserve the running P0 code. Score each eligible adapter on the full validation set and generate its test artifact in the same allocation. Reuse an existing full validation evaluation when it belongs to that checkpoint.
- **Rejected.** The parity sample and legacy penalty results do not establish full-validation rank. Transferring datasets or model weights is unnecessary for the Kaggle upload.

## C26 · 2026-12-03 · Keep Hugging Face greedy for scored output

- **Background and options.** Smoke 55136 completed on an NVIDIA A100-SXM4-40GB. The five-step GRPO trials measured 16.30 optimizer steps/min with Hugging Face and 73.58 with colocated vLLM. Paired inference matched on 46/50 texts and 46/50 parsed outputs.
- **Choice and reasons.** Use vLLM for P0 sampled training rollouts and HF greedy for all scored predictions. This uses the faster training backend and keeps the source of leaderboard and selection predictions consistent.
- **Rejected.** Treating the two inference engines as interchangeable would change four of the 50 parsed predictions. Slurm recorded 222 seconds on one GPU.

## C27 · 2026-12-03 · Register candidates before using the live submission quota

- **Background and options.** Different GPU jobs finish at different times. The daily limit applies across the team, and public scores must stay out of selection.
- **Choice and reasons.** Register immutable candidate CSV digests together with the matching 300-row validation traces. Sort by recomputed validation accuracy, query Kaggle for the current quota, and verify each CSV again at upload. Keep an in-flight receipt for reconciling ambiguous uploads. Transfer verified HPC files through Jupyter's Download button into ignored local run storage.
- **Rejected.** Guessing the quota reset or automatically retrying a network-interrupted upload risks spending a slot twice.

## C28 · 2026-12-03 · Kaggle entry 59319124

- **Background and options.** A daily slot and a verified 600-row test file were available. Eligible registered candidates were ordered by full-validation exact match.
- **Choice and reasons.** Submit `hpc-smoke-55136-vllm step 5 val 258/300 (86.00%)` using the verified plain-greedy output. The checkpoint scored 258/300 on validation.
- **Deferred.** Candidates awaiting evaluation enter the queue after verification. The public score is recorded in the submission table and excluded from model selection.

## C29 · 2026-12-03 · Kaggle entry 59319126

- **Background and options.** A daily slot and a verified 600-row test file were available. Eligible registered candidates were ordered by full-validation exact match.
- **Choice and reasons.** Submit `hpc-smoke-55136-hf step 5 val 254/300 (84.67%)` using the verified plain-greedy output. The checkpoint scored 254/300 on validation.
- **Deferred.** Candidates awaiting evaluation enter the queue after verification. The public score is recorded in the submission table and excluded from model selection.

## C30 · 2026-12-03 · Repeat quota checks through the competition deadline

- **Background and options.** The owner wants eligible candidates submitted on subsequent days. A live chat and the CPU allocation may both end before the deadline.
- **Choice and reasons.** Use a finite hourly Windows schedule on the already authenticated PC. It processes only explicitly registered candidates, checks the live allowance, verifies each file, synchronizes scores, and publishes the submission table and decision log. The deadline is enforced again inside the uploader.
- **Deferred.** A hosted workflow would need a copy of the owner's Kaggle credentials. New research directions remain with the owner.

## C31 · 2026-12-03 · Kaggle entry 59319183

- **Background and options.** A daily slot and a verified 600-row test file were available. Eligible registered candidates were ordered by full-validation exact match.
- **Choice and reasons.** Submit `local-task-a-grpo step 5 val 252/300 (84.00%)` using the verified plain-greedy output. The checkpoint scored 252/300 on validation.
- **Deferred.** Candidates awaiting evaluation enter the queue after verification. The public score is recorded in the submission table and excluded from model selection.

## C32 · 2026-12-03 · Restore monitoring from the authenticated dashboard

- **Background and options.** Jupyter allocation 55124 stopped responding and its proxy reported a DNS failure. Reloading the OOD dashboard showed a signed-in account and a completed allocation.
- **Choice and reasons.** Relaunch the same zero-GPU Jupyter application as 55228. Reuse the shared checkout, completed overlay, model cache, submission receipts and Slurm dependencies. The independent GPU jobs remain identifiable in the scratch manifest.
- **Rejected.** Rebuilding the environment or submitting duplicate training jobs would consume resources before checking their original states.

## C33 · 2026-12-03 · Attribute training and evaluation costs separately

- **Background and options.** An arm may have several evaluation jobs and share an SFT warm start and profile with other arms.
- **Choice and reasons.** Report each selected model with its own training stage, wall time, peak PyTorch allocation and Slurm GPU-hours. Show the selected checkpoint evaluation cost separately and preserve all other jobs in accounting. Restrict reward curves to the three matched GRPO arms.
- **Rejected.** Adding the shared parent stages independently to every arm would overstate total compute.

## C34 · 2026-12-03 · Select the one-epoch SFT parent on all validation rows

- **Background and options.** The independent one- and two-epoch fits both completed on A100. The fixed HF decoder scored 297/300 and 294/300 respectively.
- **Choice and reasons.** Use the one-epoch adapter for post-SFT profiling and all three GRPO arms. Its validation breakdown was 100/100 easy, 100/100 medium and 97/100 hard. Two epochs scored 99, 98 and 97 in the same strata.
- **Rejected.** The lower-scoring second epoch and training loss did not determine the warm start. The Kaggle queue requires GRPO training, so these SFT-only models serve as controls.

## C35 · 2026-12-03 · Preserve each eligible checkpoint with its scored outputs

- **Background and options.** The daily quota spans several days, and an interactive CPU session can end while GPU jobs continue. The exact adapter is required to reproduce a submission.
- **Choice and reasons.** Run official test inference for the twelve E3/E4 checkpoint candidates under Slurm after their validation jobs. Package the two PEFT files, inference commit, validation traces and verified test predictions in a private OOD download. Choose uploads on the PC in descending validation order.
- **Rejected.** A background packaging process tied to an interactive shell can disappear when its CPU node is reclaimed. Raw personal scratch paths stay in ignored local run files.

## C36 · 2026-12-03 · Kaggle entry 59319576

- **Background and options.** A daily slot and a verified 600-row test file were available. Eligible registered candidates were ordered by full-validation exact match.
- **Choice and reasons.** Submit `p0-starter-55191 step 150 val 138/300 (46.00%)` using the verified plain-greedy output. The checkpoint scored 138/300 on validation.
- **Deferred.** Candidates awaiting evaluation enter the queue after verification. The public score is recorded in the submission table and excluded from model selection.

## C37 · 2026-12-03 · Keep today's last slot available for stronger candidates

- **Background and options.** Four submissions have been accepted. The local one-step starter also has a verified test file and 138/300 validation. The matched GRPO arms are waiting for the selected SFT policy's training profile.
- **Choice and reasons.** Register the one-step starter as a standby that becomes eligible at 23:10 UTC. The hourly queue will prioritize any stronger registered candidate, and use the standby if it is the only candidate ready for the last slot.
- **Deferred.** The standby could be uploaded immediately. Its low validation score favors waiting while there is time for another eligible model.

## C38 · 2026-12-03 · Plot both E1 policies against the same training IDs

- **Background and options.** A single histogram from the frozen policy cannot show how the SFT warm start changes the distribution used to sample GRPO prompts.
- **Choice and reasons.** Produce a panel for each policy with shared axes, a bin centered at each possible rate from the 16 draws, and separate difficulty curves. Verify every training ID appears once per policy and retain counts at zero and one.
- **Rejected.** Pooling the policies would hide the change in the number of questions with no sampled reward variation.

## C39 · 2026-12-03 · Recover updated intermediate checkpoints (reverses C37)

- **Background and options.** The one-step starter logged zero reward variance. Checking its actual tensors found zero nonzero values across all 48 LoRA B matrices. Its test file was never submitted.
- **Choice and reasons.** Move that candidate to held storage. Replay the already approved A100 five-step vLLM smoke from its original SFT adapter, preserving the seed and effective training settings while saving intermediate checkpoints. Compare every candidate's tensors with the parent, evaluate changed checkpoints on all 300 validation rows, and select the best by validation exact match with an earlier-step tie break.
- **Rejected.** Using the unchanged adapter only to spend a slot would submit the base policy. The replay stays within the smoke recipe and leaves P1 experiment selection with the owner.

## C40 · 2026-12-03 · Use fresh Jupyter forms when the cached relaunch fails

- **Background and options.** OOD marked the second CPU application complete while the experiment graph was running. The cached relaunch form returned an error about a missing local sub-app form.
- **Choice and reasons.** Use the standard Jupyter launch form on the still-authenticated dashboard with the same account, CPU partition and zero GPUs. Check the scratch receipt before submitting the recovery smoke. Keep packaging and training dependencies in Slurm so they survive CPU application turnover.
- **Rejected.** Restarting P0 from the beginning or opening the standalone OOD terminal would be unnecessary.

## C41 · 2026-12-03 · Monitor and transfer through the persistent OOD dashboard

- **Background and options.** The authenticated OOD gateway outlives individual CPU applications. Jupyter's download action intermittently returned an interrupted transfer.
- **Choice and reasons.** Use OOD's **Your Jobs** view for passive monitoring and its Files app for private result archives. The Files app showed the same scratch project and transfer directory. Downloading the smoke summary from its filename link reproduced the local SHA-256 exactly. Use the native Jupyter terminal when commands or new Slurm submissions are required.
- **Rejected.** Keeping an otherwise idle CPU allocation solely for file downloads would add no value.

## C42 · 2026-12-03 · Request owner-assisted access at the Jupyter password prompt

- **Background and options.** OOD still shows a signed-in account and running Jupyter job 55347, but its Connect action opened a Jupyter Server password form. The active-jobs dashboard remains available, and the P0 Slurm dependencies were already submitted.
- **Choice and reasons.** Ask the coordinator for an owner-connected native terminal before issuing further shell submissions. Retain the existing job IDs and candidate files. Four Kaggle entries have scored.
- **Rejected.** Retrieving application credentials or typing a password is outside the task's authentication instructions.

## C43 · 2026-12-03 · Disable automatic Kaggle uploads (reverses C23, C30, C37 and C39's fifth-slot plan)

- **Background and options.** The coordinator clarified that each exact CSV requires separate approval. Four earlier uploads are recorded in the submission ledger. The fifth slot is unused.
- **Choice and reasons.** Disable the Windows task, check for running upload processes and remove the submission and scheduling commands from the local candidate tool. Continue P0 and present validation scores by difficulty, the candidate CSV and its digest for review.
- **Rejected.** The earlier daily-slot handoff no longer governs submissions. The retained candidate records are for the coordinator's decision.

## C44 · 2026-12-03 · Monitor P0 through the authenticated dashboard (reverses C42)

- **Background and options.** The coordinator specified the Connect to Jupyter action in My Interactive Sessions, followed by a fresh CPU Jupyter launch if needed. Connect again opened a password form, and the standard application launch form returned a missing sub-app form error.
- **Choice and reasons.** Use the existing OOD Active Jobs and Files views. All P0 training, evaluation, ranking and report export jobs already have Slurm IDs. The frozen-policy profile directory contains the finished profile, history and statistics. Only a failed job requiring a new shell command would need another terminal.
- **Rejected.** Owner-assisted login is unnecessary for monitoring and downloading the existing experiment outputs.

## C45 · 2026-12-03 · Choose validation examples before seeing GRPO scores

- **Background and options.** A lexical ordering of run names can illustrate step 100 when step 50 has the same score and was selected by the numeric checkpoint rule.
- **Choice and reasons.** Illustrate a highest-scoring run. At equal scores prefer a numbered checkpoint, then the lowest step, then the arm name. Include at least one correct example from each difficulty when available. Show every failure if fewer than five exist.
- **Rejected.** Filling missing failures with examples from a different checkpoint would misrepresent the selected model.

## C46 · 2026-12-03 · Preserve completed checkpoints and recover the requested step count

- **Background and options.** Slurm completed the three GRPO training jobs, but the step-200 evaluator could not find its adapter. The E3 trainer directory contains checkpoints 50, 100 and 150. E3 history records a final optimizer step of 195.
- **Choice and reasons.** Keep the completed evaluations, diagnose the pinned trainer's step accounting, and recover a genuine step 200 using the saved training state where possible. Preserve the requested seed, curriculum, optimizer and reward settings. Score a checkpoint under its actual optimizer step.
- **Rejected.** Presenting the saved step-195 policy as step 200 would hide a difference in training exposure. Repeating successful earlier evaluations would consume additional GPU time.

## C47 · 2026-12-03 · Rerun the matched reward comparison from SFT (revises C46)

- **Background and options.** All three initial histories end at step 195. A Trainer checkpoint retains the optimizer and global Python RNG. It omits the private Bernoulli reward RNG and does not establish continuity of vLLM sampling.
- **Choice and reasons.** Rerun all three arms to a verified 200 optimizer steps in a separate directory, using the original one-epoch SFT adapter, original post-SFT profile, seed and reward configurations. Evaluate each new trajectory at all four checkpoints. Keep the original results and account for both attempts.
- **Rejected.** Resuming from step 150 would create branches with different random states. Counting the step-195 adapter as step 200 would mislabel it. A fresh six-hour zero-GPU JupyterLab session was launched from the standard OOD form, and its dashboard Connect button opened JupyterLab successfully.

## C48 · 2026-12-03 · Match sampler length to complete prompt groups

- **Background and options.** In TRL 0.18.1 the sampler counts all 506 curriculum entries in its length but iterates only complete 32-prompt groups. The 480 entries used per epoch yield 15 optimizer updates. Transformers allocated 13 epochs using the overstated length, ending at 195 updates.
- **Choice and reasons.** Preserve TRL's sampling iterator, shuffling and training settings. Override its reported length to count complete groups, and fail the stage if its actual optimizer step or scheduled final checkpoint is missing. The planner now allows 14 epochs to reach exactly 200 steps. A CPU test compares reported and actual iterator lengths on the original 506-entry shape.
- **Rejected.** Adding examples or padding the curriculum would change the sampling distribution. Raising the configured maximum above 200 would change scheduling and would still need a separate stopping condition.

## C49 · 2026-12-03 · Retire superseded evaluations that never obtained a working node

- **Background and options.** The initial attempt produced seven scored checkpoints with private test files. Slurm cancelled the first attempt's random step-50 evaluation during provisioning. The format step-50 evaluation and the corresponding two test jobs were still pending. The three absent step-200 adapters had already caused the other evaluation failures.
- **Choice and reasons.** Cancel the three pending jobs from the superseded attempt and its impossible downstream dependencies. Retain its seven completed files, all stage histories and accounting. The matched rerun scores all twelve checkpoints independently.
- **Rejected.** Provisioning replacement nodes for the old and the corrected graph concurrently would duplicate a comparison whose requested endpoint the old graph never reached.

## C50 · 2026-12-03 · Isolate the corrected Slurm graph and verify the final step

- **Background and options.** The original run contains completed model and evaluation artifacts. Overwriting its directories would obscure which sampler produced the evidence.
- **Choice and reasons.** Submit the three corrected fits in an isolated checkout and run directory. Copy each arm's resolved configuration, change only its output path, and use the same SFT adapter and pass-rate file. A zero-GPU gate checks the actual 200-step history and numbered checkpoint before all four HF evaluations. Rank on the exact 300 official validation IDs.
- **Rejected.** Reusing the previous evaluation directories or mixing checkpoints across trajectories would make the cost and checkpoint comparison ambiguous.

## C51 · 2026-12-03 · Submit the verified 200-step comparison

- **Background and options.** The corrected trainer and launcher passed the native CPU-node preflight against the original resolved configurations, checkpoint parent and profile.
- **Choice and reasons.** Submit A100 training jobs 55491 (exact), 55497 (format) and 55503 (random) from commit `fa5e9d9`. Jobs 55492–55509 gate, evaluate and rank their checkpoints. Jobs 55510–55521 only prepare private candidate files; zero-GPU job 55522 packages outputs and Slurm accounting after the candidate jobs finish.
- **Rejected.** Publishing prediction files or sending any candidate to Kaggle is outside the current approval. Candidate selection uses all 300 validation rows.

## C52 · 2026-12-03 · Apply the prespecified checkpoint tie break

- **Background and options.** All twelve corrected checkpoints were scored on the same 300 validation IDs. Exact reward scored 298 at every checkpoint. Format reached 297 at steps 50 and 150. Random reached 293 at steps 50 and 100.
- **Choice and reasons.** Report step 50 for each arm, following the earliest-step tie break. Recompute the paired changes and retain the exact candidate files for separate coordinator review. The selected exact policy corrected two SFT errors and introduced one. Only two failures exist for its requested error analysis.
- **Rejected.** Choosing among equal validation scores by private test predictions or leaderboard results would change the selection rule. The P1 plan remains a proposal.

## C53 · 2026-12-03 · Recover three private inference files on one A100

- **Background and options.** All twelve A100 validation runs and ranking completed. Slurm held three private test jobs after failing to retrieve their user environment. Each had one restart, zero priority and no start time. An explicit release failed for each.
- **Choice and reasons.** Preserve the nine completed private files. Submit only the three missing HF predictions serially inside one fresh A100 allocation (55630), keeping the same hardware, protocol and validated adapters. Replace the obsolete archive dependency with zero-GPU job 55631. The old held jobs consumed no recorded GPU-hours.
- **Rejected.** Restarting training or validation would add no evidence. Changing inference hardware is deferred unless the fresh A100 allocation also fails.

## C54 · 2026-12-03 · Close P0 with verified private candidates and a P1 proposal

- **Background and options.** All three corrected histories record 200 optimizer steps. All twelve checkpoints have official validation scores and 600-row private files. The serial A100 job completed in 12 minutes 31 seconds. The seven candidates present in both training attempts have identical adapter and CSV digests.
- **Choice and reasons.** Publish the seven-arm results, twelve validation and digest records, measured curves, all two failures of the strongest run and reconciled GPU-hours. Keep predictions and weights in the private workspace. Propose a second rollout seed and earlier checkpoints to resolve the one-question GRPO gain.
- **Deferred.** The coordinator chooses P1 and approves any exact CSV individually. No matched candidate has been uploaded.

## C55 · 2026-12-04 · Run the owner-selected P1 seed replication

- **Background and options.** P0's best exact-reward GRPO policy improves one question over its one-epoch SFT parent at seed 42. The owner selected a second rollout seed for exact-answer and format-only reward arms, saving steps 10, 25 and 50, from the same fixed SFT checkpoint and evaluating the same 300 validation IDs.
- **Choice and reasons.** Use seed 43, the next deterministic seed after P0's 42, for both matched arms. Preserve the P0 training recipe, fixed SFT adapter and training pass-rate profile, and HF greedy inference protocol. Configure 50 optimizer steps with saves every five steps so the requested steps 10, 25 and 50 exist; evaluate and produce matching 600-row test candidates only for those requested steps. Compare each answer by validation row ID against SFT.
- **Deferred.** New reward shaping, longer SFT and checkpoint averaging await this replication and the requested failure-mode audit.

## C56 · 2026-12-04 · Use all five authorized Kaggle slots

- **Background and options.** The owner authorized up to five Kaggle entries per UTC day and explicitly revoked C43's per-CSV approval restriction. Five P0 candidates had been validated and 2026-12-04 daily slots were available.
- **Choice and reasons.** Submit E3 steps 50, 200, 100 and 150 plus E4a format step 50. Kaggle recorded public scores 0.99444, 0.98888, 0.97777, 0.99444 and 0.97777, respectively. Selection remains based on all 300 validation IDs, with public scores as a check.
- **Evidence.** Kaggle submission references, UTC times and CSV SHA-256 values are recorded in `reports/kaggle_submissions.md`.

## C57 · 2026-12-04 · Draft the report from verified P0 and reserve P1 slots

- **Background and options.** The assignment permits any report format, requires a PDF of at most eight pages and specifies results, methodology, training-reward figure, successes/failures, citations and a public repository link. P1 must complete before the draft can be final.
- **Choice and reasons.** Draft in Markdown and build a PDF with a reproducible local script. Include verified P0 figures/results, Kaggle scores, and explicit placeholders for team member names and P1 numbers. Keep the report under the page limit.
- **Blocker.** P1 cannot be launched or evaluated until an OOD Jupyter terminal accepts input: the embedded browser host reports unavailable, and native Orca window input fails activation. The P0-backed draft remains reviewable while terminal access is restored.

## C58 · 2026-12-04 · Audit P0 test completions before interpreting leaderboard errors

- **Background and options.** Test labels are hidden, but each P0 test candidate retained one completion trace and a finish reason. A malformed output or token-cap stop can be distinguished from an unobservable arithmetic error.
- **Choice and reasons.** Audit all twelve matched P0 candidate traces (7,200 rows) for finish reasons, parser sentinel and maximum text length. Report arithmetic test error counts as unobservable without labels.
- **Result.** Every completion ended with `stop`; no prediction used `-999999`; maximum completion text length was 77 characters. There is no evidence of test truncation or invalid formatting in these traces. The two selected validation failures are arithmetic: a tens-place multiplication product and a final subtraction.

## C59 · 2026-12-04 · Restore HPC access with a fresh zero-GPU Jupyter session

- **Background and options.** Existing OOD Jupyter sessions had completed and their old terminal websocket was terminated. The native Orca browser surface could not accept input; Orca's built-in browser remained connected to the signed-in OOD dashboard.
- **Choice and reasons.** Launch a fresh six-hour CPU-only JupyterLab session with scratch as its root, open a new Jupyter terminal, and use the detached Slurm workflow for all model work. The remote repository fast-forwarded to public commit `c79fa12`.
- **Execution.** P1 exact and format training were submitted as Slurm jobs 55804 and 55805 on separate A100 nodes; validation and test inference jobs 55810–55821 depend on their corresponding training jobs. The A100 allocations are detached from the browser session.

## C60 · 2026-12-04 · Point P1 at the fixed P0 SFT checkpoint
- **Background and options.** Both initial P1 submissions failed before training because the new scratch checkout does not have the default `runs/e2_sft/adapter` path; validation and test jobs therefore remained dependency-blocked. The same P0 run artifacts were available at `runs/p0-20261203T213640Z-p0/`, including the fixed SFT adapter and its profile.
- **Choice and reasons.** Set both P1 configs to the P0 artifact paths and verified that the adapter was produced by the project SFT stage, carries the configured LoRA ranks/modules, and is the SFT result used for P0. Allow legacy P0 SFT artifacts only when the sibling recorded run config and PEFT adapter config both verify stage, base model and the exact configured LoRA specification, then resubmit.
- **Rejected.** Running P1 from the base model or reusing a GRPO adapter would break the seed study's fixed-SFT control. Training another SFT checkpoint would no longer be the same fixed checkpoint.
- **Execution.** The first exact and format jobs terminated after detecting the missing adapter path; no GRPO optimization steps ran. New job IDs and final outcomes will be recorded after resubmission.

## C61 · 2026-12-04 · Add the required final artifacts and report evidence
- **Background and options.** The assignment requires the codebase to contain the final LoRA adapter (or a download link), final submission CSV and exact inference script; it also requires an executed results notebook with validation accuracy by difficulty, final trainable parameter count and a reward plot. Earlier C54 kept weights and row-level CSVs private.
- **Choice and reasons.** Follow the coordinator's owner-authorized reversal of C54: publish the selected adapter and its exact 600-row CSV under `final/`, record hashes in the ledger and provide reproduction instructions using the fixed HF greedy inference script. Update the notebook and report from P0/P1 results, include SFT-trace provenance and coding-assistant/starter-code citations, and keep the PDF within eight pages. Keep the owner-supplied team-name placeholder until the owner sends the solo member's exact name.
- **Execution.** Added a dependency-gated P1 inference submitter for steps 10, 25 and 50 in both reward arms, with paired validation and test predictions; job IDs and candidate selections will be logged when submission completes.

## C62 · 2026-12-04 · Use the owner-confirmed solo author name
- **Background and options.** The assignment report requires team member names. The owner confirmed that the project is solo and supplied the author name Kaiwen Yang.
- **Choice and reasons.** Replace the report placeholder with “Kaiwen Yang (solo)” and identify the project author in the README. Include no email address or NetID.

## C63 · 2026-12-04 · Identify the competition submission on the report
- **Background and options.** The coordinator confirmed that graders need a direct mapping from this report and public repository to the Kaggle entry.
- **Choice and reasons.** Add the owner-provided Kaggle team `Kevin_1220`, username `kevin1220`, and competition `nyu-dl-f26-project-2` to the report cover and README. Keep the author identity separate and do not include an email or NetID.

## C64 · 2026-12-04 · Complete report disclosure and provenance details
- **Background and options.** The assignment requires methodological disclosure, citations for reused starter code and coding assistants, and training time/GPU details for the reported methods.
- **Choice and reasons.** Name `grpo_arith/traces.py` and state it generates traces only from the 1,800 provided training examples and answers. Cite the supplied starter files and the coding assistants, and report the measured A100 Slurm elapsed time for the starter, both SFT runs, and P0 reward arms. Preserve the eight-page maximum.
- **Deferred.** Final candidate results, reward table outputs, and the final adapter/CSV hashes will be filled after P1 inference and selection.

## C65 · 2026-12-04 · Reconcile P0 documentation with the authorized Kaggle uploads
- **Background and options.** The P0 README still claimed matched submissions were disabled and P1 awaited coordinator approval after the owner had authorized all daily slots and the five 2026-12-04 uploads had been made.
- **Choice and reasons.** Update the README to record the C43 reversal, point to the submission ledger, and replace the stale P1 proposal with the executed seed-43 design and project report.

## C66 · 2026-12-04 · Package P1 metrics, predictions and adapter files for analysis
- **Background and options.** P1 artifacts and checkpoints live on HPC scratch; validation rows are needed to compare each seed-43 checkpoint against SFT, while test CSVs and traces are needed for audit and candidate transfer. The local workspace keeps run outputs ignored.
- **Choice and reasons.** Package only P1 stats, configs, histories, validation/test CSVs and traces, and LoRA adapter config/weights in one authenticated OOD download. Keep the per-row evidence local and ignored after analysis; only the selected final adapter and submission CSV will be published under the owner-authorized exception.
- **Rejected.** Copying optimizer state or unrelated checkpoint files would enlarge the transfer without helping report, validation or artifact reproduction.

## C67 · 2026-12-04 · Record measured P1 seed-43 validation and test behavior
- **Background and options.** The second rollout seed is being evaluated from the exact fixed P0 SFT adapter with the same prompts, 300 validation IDs, one greedy completion and 128-token cap. Some Slurm inference jobs were delayed/requeued while OOD terminal websockets became unavailable; completed files remain readable through the OOD file browser.
- **Choice and reasons.** Compare every saved P1 step against the paired SFT traces and use full validation accuracy with earliest-checkpoint tie-break for candidate selection. Keep public Kaggle scores secondary.
- **Observed.** Exact step 10 is 299/300 (100 easy, 100 medium, 99 hard), fixing SFT IDs 0009 and 0137 with no regressions; step 50 is 298/300 and additionally regresses ID 0095. Format-only step 10 remains at 297/300 with the same errors as SFT; step 25 falls to 296/300, fixing ID 0137 and regressing ID 0105. All P1 test completions from the exact step-10 candidate stopped normally; all 600 parsed to integers and the longest contained 22 whitespace-delimited tokens, below the configured 128-token cap. Full P1 table waits on the two delayed step outputs.
- **Rejected.** Changing output format or adding inference-time repair is not supported by the completion audit and would violate the single plain-greedy protocol.

## C68 · 2026-12-04 · Evaluate a tied-checkpoint LoRA average
- **Background and options.** P1 exact-reward steps 10 and 25 both scored 299/300, fixed the same two SFT errors and had no regression. A simple 50/50 average of their adapter tensors could smooth updates without changing the architecture or inference protocol.
- **Choice and reasons.** Average the matching 964,608-parameter LoRA tensors from checkpoints 10 and 25, then run the complete 300-question validation set with the repository's HF greedy inference path and 128-token cap.
- **Result.** The averaged adapter scored 299/300 (easy 100, medium 100, hard 99) and generated exactly the same 300 predictions as step 10. Keep step 10 by the earliest-checkpoint tie-break; averaging adds no measured benefit.
- **Environment note.** The system Python lacked PEFT, so use the repository `.venv` with its pinned project dependencies; no code changes were needed.

## C69 · 2026-12-04 · Complete the P1 validation table despite queued HPC inference
- **Background and options.** Three inference jobs remained queued with Slurm reason `BeginTime`, including format-only step-50 validation. The same test/inference setup is available locally, and the project CUDA environment and model cache are present.
- **Choice and reasons.** Evaluate format-only step 50 with the repository's exact HF greedy validation pipeline on the local RTX 5060 Laptop GPU. Disclose the hardware difference; the row's listed training GPU/time remain the A100 training run.
- **Result.** Format-only step 50 is 297/300 (100 easy, 100 medium, 97 hard), with exactly the same predictions as the fixed SFT parent. The six P1 validation scores are now available. The two still-queued A100 inference jobs concern non-selected test CSVs; the selected step-10 test CSV is available and validated.

## C70 · 2026-12-04 · Add the requested controlled q/v LoRA variation
- **Background and options.** The starter comparison differed from the main method in both LoRA placement/rank and the GRPO recipe, so it cannot attribute performance differences to adapter configuration. The owner asked for one low-cost controlled variation using the starter q/v rank-8 placement but the P1 one-epoch SFT and exact-reward GRPO schedule.
- **Choice and reasons.** Add a one-epoch rank-8 q/v SFT config (540,672 trainable parameters) and seed-43 exact-reward GRPO with the same 50-step P1 recipe, shared training-only P0 curriculum profile, and evaluation checkpoints 10, 25 and 50. The shared profile keeps the GRPO curriculum fixed so LoRA placement is the controlled configuration change.
- **Deferred.** SFT and GRPO accuracies, checkpoint changes, training elapsed times, and test CSV hashes will be recorded after the detached HPC jobs finish.

## C71 · 2026-12-04 · Address the coordinator's report review
- **Background and options.** Review found a stale pre-P1 conclusion, a compressed P0-only figure, ambiguous per-checkpoint training times, and insufficient discussion of configuration tradeoffs and lessons.
- **Choice and reasons.** Reconcile the limitations conclusion with both rollout seeds; render one full-width figure with P0 and P1 curves; label seed-43 times as each 50-step run's total; add the requested lessons and representative medium and hard successes. Keep the report under the eight-page limit and put the course line, author, repository, and Kaggle identity on separate cover lines.
- **Result.** The rebuilt PDF remains four pages. The figure is full width with enlarged axis labels and legend; notebook outputs display the same combined figure. The final LoRA table awaits the controlled q/v run.

## C72 · 2026-12-04 · Launch the matched q/v rank-8 LoRA control
- **Background and options.** The report review asks for a controlled test because the supplied starter changes LoRA placement and the GRPO recipe together. The q/v rank-8 run can isolate placement/rank while preserving the same one-epoch SFT warm start and seed-43 exact-reward GRPO recipe.
- **Choice and reasons.** Submit detached A100 SFT and GRPO jobs followed by full validation and test inference for steps 10, 25, and 50. Keep the report provisional until these outputs are evaluated.
- **Execution.** Slurm submitted SFT job 56106 and dependent GRPO job 56107 through the OOD Jupyter terminal; dependent SFT validation and six checkpoint inference jobs are queued by the same script. Training results, elapsed times, and exact prediction changes remain pending.

## C73 · 2026-12-04 · Align the controlled GRPO adapter configuration
- **Background and options.** The first controlled GRPO job failed before training because it inherited the main method's mixed LoRA rank/placement from its base config while loading the q/v rank-8 SFT adapter.
- **Choice and reasons.** Override the GRPO config's LoRA fields to match the q/v rank-8 adapter exactly, then rerun the detached chain. Reuse completed SFT job 56106 instead of spending A100 time repeating it; the submitter accepts an existing successful SFT job ID for this purpose.
- **Result.** The exception was `The SFT adapter LoRA settings do not match cfg['lora']`. SFT job 56106 completed in 1:42; GRPO job 56107 failed in 0:47 and all dependent inference jobs were skipped. The corrected config is ready to pull and resubmit; the failed attempt will not be reported as an experiment result.

## C74 · 2026-12-04 · Resume the q/v rank-8 control after configuration repair
- **Choice and reasons.** Pulled the exact LoRA override and reused the completed q/v SFT result, avoiding a duplicate fit. Submitted GRPO and its dependent SFT/checkpoint inference evaluations with the same validation IDs and test order.
- **Execution.** GRPO job 56124 was accepted after SFT job 56106; the submitter also queued SFT validation and validation/test inference for checkpoints 10, 25, and 50. Results and runtime are pending.

## C75 · 2026-12-04 · Reproduce final inference from a fresh clone on the laptop GPU
- **Background and options.** The coordinator highlighted that graders may independently run the committed final adapter on the test set and a fresh hidden set. The selected validation result was measured on an A100, while current laptop hardware is an RTX 5060.
- **Choice and reasons.** Clone `origin/main` into a separate temporary directory, then run the documented HF greedy command from that clone for both `validation.csv` and `test.csv` on the RTX 5060. Compare all validation answers with the expected score and all 600 test answers against the committed CSV; preserve the selected adapter regardless of numeric differences.
- **Deferred.** Runtime, validation accuracy, test row match count, and any cross-GPU differences will be recorded after execution.

## C76 · 2026-12-04 · Clarify which two-epoch SFT run was performed
- **Background.** Report review caught wording that could imply the two-epoch SFT experiment came from the supplied starter.
- **Choice and reasons.** Change it to “Our two-epoch SFT trial,” which accurately identifies this project's experiment.
- **Result.** Report source corrected; final PDF rebuild and push are pending with the next complete report update.

## C77 · 2026-12-04 · Record fresh-clone cross-GPU reproduction
- **Background and options.** The coordinator requested running the exact final README inference command from a fresh clone on the RTX 5060 for validation and test, comparing all test answers with the A100-generated committed CSV, and investigating batch and precision differences without changing the selected adapter.
- **Choice and reasons.** Keep the P1 seed-43 step-10 adapter and documented batch-8 command unchanged while checking numerical repeatability. Both platforms use BF16 weights and left padding, but the software stacks differ (A100 PyTorch 2.6.0+cu124; laptop RTX 5060 PyTorch 2.7.1+cu128).
- **Result.** The RTX 5060 exact command returned 299/300 validation accuracy and matched 597/600 test predictions. The three changed IDs are test_0384 (78*9), test_0442 (54*77-78), and test_0592 (67*6). A batch-size-1 probe changed the 0442 prediction to match A100 while the other two stayed at their RTX batch-8 answers, so batching explains one mismatch but not all. A full 600-row batch-size-1 comparison is still running. No causal attribution beyond observed batch sensitivity is claimed; README and report now disclose the tested hardware and results.
- **Decision.** Do not change the adapter or official inference path based on the partial probe; wait for the full singleton comparison before deciding whether a batching fix is warranted.

## C78 · 2026-12-04 · Keep batch-8 inference after full singleton comparison
- **Background and options.** The batch-size-1 full test run was intended to determine whether the one batch-sensitive mismatch could be fixed reproducibly across hardware.
- **Result.** The full RTX 5060 batch-size-1 test completed in 3,149.56 seconds, parsed all 600 answers, and matched 596/600 answers in the A100-generated CSV. It fixed `test_0442`, retained differences on `test_0384` and `test_0592`, and introduced differences on `test_0123` and `test_0355`. Batch size 8 matched 597/600, so singleton batching lowers parity.
- **Choice and reasons.** Keep the selected adapter and batch-8 inference path. Record both match counts in `final/README.md` and the report; do not claim a complete deterministic fix across GPUs.

## C79 · 2026-12-04 · Report the available controlled q/v rank-8 results
- **Background.** The coordinator requested a matched q/v rank-8 LoRA control and warned against retaining a forward reference if its evaluation was incomplete at report time.
- **Result.** The one-epoch q/v SFT parent scored 294/300; exact-reward seed-43 step 25 scored 294/300 and step 50 scored 295/300. The step-10 validation output was not present; its Slurm job had been pending and no score is claimed.
- **Choice and reasons.** Include the actual parent, step-25, and step-50 results with parameter counts and A100 training times, and state explicitly that step 10 was unavailable at report cutoff. Replace the stale “is underway” forward reference with these completed results.

## C80 · 2026-12-04 · Rank cheap candidates by validation accuracy, then answer margin
- **Background and options.** Cross-GPU comparison showed several test predictions change with hardware or batch composition, suggesting sensitivity near token-decision boundaries. Candidate selection remains restricted to all 300 labeled validation rows; test labels are unavailable and must not be inferred or used.
- **Choice and reasons.** Before computing candidate results, rank candidates first by full validation exact-match count, then by mean per-row minimum top-1/top-2 log-probability gap over tokens on the generated `FINAL:` answer digits. Compute the same label-free answer-digit margin for every validation and test row of the selected adapter, and report whether validation errors are concentrated among low-margin rows. Consider a P0-E3-step50/P1-step10 LoRA weight average, then the step100/150 variants if useful, plus cheap single-adapter alternatives. Only validated single adapters with identical greedy inference and accuracy-first ranking can enter the four-row test queue.
- **Cutoffs.** Define low-margin as a minimum answer-digit gap of at most 0.5 nats (top-choice odds no greater than 1.65:1) before inspecting the scores. Evaluate all candidates locally on the RTX 5060 with the same HF batch-8 greedy path for a hardware-matched comparison. Evaluate step100/150 averages only if candidate A ranks above P1 step10 under the declared accuracy/margin ordering.

## C81 · 2026-12-11 · Make the final training chain reproducible from a fresh clone
- **Background.** Final review found the P1 configs reference a dated P0 run directory absent from a fresh checkout, and the README only showed inference, not the training chain.
- **Choice and reasons.** Keep the historical configs intact and document explicit `--adapter` and `--profile-path` overrides that point to the fresh-clone E2 SFT and E1 SFT profile outputs. Include commands for exact-reward P1 seed 43, format-only P1 seed 43, and the q/v rank-8 control, plus validation/test checkpoint inference commands.

## C82 · 2026-12-11 · Reconcile Kaggle record and report with final upload
- **Background.** The owner reported submission 59720028 of the already selected P1 seed-43 step-10 CSV, public score 0.98888. The public split contains 180 rows, so a single row changes the score by about 0.0056.
- **Choice and reasons.** Add the five existing 2026-12-04 P0 uploads and the final 2026-12-11 upload to the Kaggle ledger with CSV SHA-256 values. Update the report to distinguish the final submission score from the best public score (P0 E3 steps 50 and 150), retain validation-based selection, and leave a note to add the private score after competition close.

## C83 · 2026-12-11 · Keep the averaging utility and remove unreported margin analysis
- **Background.** Final review found `reports/average_adapters.py` was used to produce the reported P1 step-10/25 average, while `reports/compute_answer_margins.py` had results that were not incorporated into the report.
- **Choice and reasons.** Commit the averaging utility and add a one-line usage note so the reported experiment is reproducible. Delete the unreported margin-analysis script rather than leave an unsupported artifact. Do not add candidate experiments; step 3 is closed.
