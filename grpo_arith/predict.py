"""Greedy inference stage for validation and submission data."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from reward import INVALID, parse_answer
from .inference import (
    GREEDY_REPETITION_PENALTY,
    cleanup_inference,
    format_prompts,
    generate_completions,
    load_inference,
    validate_max_tokens,
)


def run(cfg: dict[str, Any], recorder: Any) -> list[dict[str, Any]]:
    """Run deterministic HF/vLLM generation and write predictions and metrics.

    ``cfg`` is the flat stage configuration. The recorder owns stats/history
    serialization; this stage supplies inference counts and accuracy metrics.
    """
    backend = cfg.get("backend", "hf")
    if backend not in {"hf", "vllm"}:
        raise ValueError("backend must be 'hf' or 'vllm'")

    input_path = Path(cfg.get("data", "validation.csv"))
    output_dir = Path(cfg.get("output_dir", "run"))
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(cfg.get("batch_size", 8))
    limit = int(cfg.get("limit", 0) or 0)
    max_tokens = validate_max_tokens(cfg.get("max_completion_length", 128))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    with input_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit > 0:
        rows = rows[:limit]

    model, tok, model_stats = load_inference(cfg)
    adapter_parameters = model_stats["adapter_parameters"]
    frozen_parameters = model_stats["frozen_parameters"]

    predictions: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = format_prompts(tok, batch)
        finish_reasons = []
        completions = generate_completions(
            model, tok, prompts, backend=backend, max_tokens=max_tokens, finish_reasons=finish_reasons
        )
        for row, completion, reason in zip(batch, completions, finish_reasons, strict=True):
            prediction = parse_answer(completion)
            predictions.append({"id": row["id"], "answer": prediction})
            trace: dict[str, Any] = {
                "id": row["id"],
                "expression": row.get("expression"),
                "completion": completion,
                "finish_reason": reason,
                "prediction": prediction,
            }
            if "difficulty" in row:
                trace["difficulty"] = row["difficulty"]
            if row.get("answer", "") != "":
                gold = int(row["answer"])
                trace["gold"] = gold
                trace["correct"] = prediction == gold
            traces.append(trace)

    with (output_dir / "submission.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "answer"])
        writer.writeheader()
        writer.writerows(predictions)
    (output_dir / "traces.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in traces),
        encoding="utf-8",
    )

    labeled = [
        (row, pred["answer"]) for row, pred in zip(rows, predictions)
        if row.get("answer", "") != ""
    ]
    accuracy: dict[str, float | None] = {}
    subset_counts: dict[str, int] = {}
    levels = ("all", "easy", "medium", "hard")
    for level in levels:
        subset = [
            (row, pred) for row, pred in labeled
            if level == "all" or row.get("difficulty", "").lower() == level
        ]
        subset_counts[level] = len(subset)
        accuracy[level] = (
            sum(pred == int(row["answer"]) for row, pred in subset) / len(subset)
            if subset else None
        )
        if subset:
            print(f"{level}: {accuracy[level]:.2%} exact match (n={len(subset)})")
    parseable = sum(row["answer"] != INVALID for row in predictions)
    extra = {
        "accuracy": accuracy,
        "subset_counts": subset_counts,
        "strict_parse_rate": parseable / len(predictions) if predictions else None,
        "predictions": len(predictions),
        "adapter_parameters": adapter_parameters,
        "active_trainable_parameters": 0,
        "frozen_parameters": frozen_parameters,
        "backend": backend,
        "decoding": {"mode": "greedy", "completions_per_question": 1,
                     "max_new_tokens": max_tokens, "repetition_penalty": GREEDY_REPETITION_PENALTY,
                     "prompt": "reward.messages", "parser": "reward.parse_answer"},
    }
    history = [{"stage": "predict", **extra}]
    recorder.finish(history, adapter_parameters, **extra)
    cleanup_inference(model_stats)
    return history
