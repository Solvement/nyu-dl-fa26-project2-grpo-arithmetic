# Final model and submission

This directory holds the selected LoRA adapter and its exact 600-row Kaggle submission CSV. The selected candidate is chosen by exact-match accuracy on all 300 official validation questions; the public leaderboard is a secondary check.

## Reproduce the submission

From the repository root, with the project environment installed and the official `test.csv` available:

```bash
python -m grpo_arith --config configs/e0_base.json --adapter final/adapter --data test.csv --output-dir final/reproduction --no-use-vllm
```

This uses the fixed HF greedy path in `grpo_arith/inference.py`, the shared project prompt and parser, one completion per question, and at most 128 new tokens. Compare `final/reproduction/submission.csv` with `final/submission.csv`; verify it with `python -m grpo_arith.submission final/reproduction`.
