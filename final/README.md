# Final model and submission

This directory holds the selected LoRA adapter and its exact 600-row Kaggle submission CSV. The selected candidate is P1 E3 exact reward, rollout seed 43, step 10: 299/300 validation answers correct (100 easy, 100 medium, 99 hard). Checkpoint selection uses all 300 official validation questions; the public leaderboard is a secondary check. The adapter uses 964,608 trainable parameters and took 15:09 on one NVIDIA A100-SXM4-40GB.

SHA-256:

- `adapter/adapter_model.safetensors`: `8581d77fb61cd95b79494f1454650309cd0df55a10c2cbcf32b829a95220ad20`
- `submission.csv`: `d0d12fd99b03a026b5afee26dc91ef4bb9e3075e4f676930408c9fde9ad9eab1`

The CSV has 600 rows, IDs in the official `test.csv` order, integer answers, and no parser sentinel. P1 step 10 uses the same HF greedy inference protocol as the validation run: one completion per question, at most 128 new tokens, and no inference-time tools.

## Reproduce the submission

From the repository root, with the project environment installed and the official `test.csv` available:

```bash
python -m grpo_arith --config configs/e0_base.json --adapter final/adapter --data test.csv --output-dir final/reproduction --no-use-vllm
```

This uses the fixed HF greedy path in `grpo_arith/inference.py`, the shared project prompt and parser, one completion per question, and at most 128 new tokens. Compare `final/reproduction/submission.csv` with `final/submission.csv`; verify it with `python -m grpo_arith.submission final/reproduction`.
