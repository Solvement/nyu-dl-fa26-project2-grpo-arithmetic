"""Training-set-only grouped stochastic inference profile (T=1)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reward import INVALID, parse_answer
from .inference import (
    cleanup_inference,
    format_prompts,
    generate_completions,
    load_inference,
    validate_max_tokens,
)


def run(cfg: dict[str, Any], recorder: Any) -> list[dict[str, Any]]:
    """Generate k temperature-1 samples per training row in HF batches."""
    import torch

    if cfg.get("backend", "hf") != "hf":
        raise ValueError("profile supports backend='hf' only")
    from grpo_arith.data import load_train_rows

    rows = load_train_rows()
    limit = int(cfg.get("limit", 0) or 0)
    if limit > 0:
        rows = rows[:limit]
    output_dir = Path(cfg.get("output_dir", "run"))
    output_dir.mkdir(parents=True, exist_ok=True)
    profile_path = Path(cfg.get("profile_path", output_dir / "profile.json"))
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    batch_size = int(cfg.get("batch_size", 8))
    k = int(cfg.get("k", 4))
    max_tokens = validate_max_tokens(cfg.get("max_completion_length", 64))
    seed = int(cfg.get("seed", 42))
    if batch_size < 1 or k < 1:
        raise ValueError("batch_size and k must be positive")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model, tok, model_stats = load_inference(cfg)
    frozen_parameters = model_stats["frozen_parameters"]

    expanded: list[tuple[dict[str, Any], int]] = [
        (row, sample_no) for row in rows for sample_no in range(k)
    ]
    correct_by_id = {row["id"]: 0 for row in rows}
    for start in range(0, len(expanded), batch_size):
        batch = expanded[start:start + batch_size]
        prompts = format_prompts(tok, [row for row, _ in batch])
        completions = generate_completions(
            model, tok, prompts, backend="hf", max_tokens=max_tokens, sampled=True
        )
        for (row, _), completion in zip(batch, completions, strict=True):
            prediction = parse_answer(completion)
            gold = int(row["answer"])
            correct_by_id[row["id"]] += int(prediction != INVALID and prediction == gold)

    output = [
        {
            "id": row["id"],
            "expression": row["expression"],
            "p": correct_by_id[row["id"]] / k,
            "k": k,
            "correct": correct_by_id[row["id"]],
        }
        for row in rows
    ]

    profile_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    correct = sum(item["correct"] for item in output)
    extra = {
        "profile_rows": len(output),
        "profile_samples": len(output) * k,
        "profile_correct": correct,
        "profile_accuracy": correct / (len(output) * k) if output else None,
        "profile_k": k,
        "active_trainable_parameters": 0,
        "adapter_parameters": model_stats["adapter_parameters"],
        "frozen_parameters": frozen_parameters,
        "backend": "hf",
    }
    history = [{"stage": "profile", **extra}]
    recorder.finish(history, model_stats["adapter_parameters"], **extra)
    cleanup_inference(model_stats)
    return output
