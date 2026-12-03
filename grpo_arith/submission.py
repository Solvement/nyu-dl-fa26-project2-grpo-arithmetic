"""Verify that a test submission contains the recorded greedy predictions."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from reward import parse_answer


def verify(directory: Path, test: Path) -> dict:
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    stats = json.loads((directory / "stats.json").read_text(encoding="utf-8"))
    protocol = stats["decoding"]
    if (cfg["stage"] != "predict" or not cfg.get("adapter") or Path(cfg["data"]).name != "test.csv"
            or cfg.get("limit") or stats["active_trainable_parameters"] != 0
            or not 0 < stats["adapter_parameters"] <= 1_000_000
            or not 1 <= cfg["max_completion_length"] <= 128
            or protocol != {"mode": "greedy", "completions_per_question": 1,
                            "max_new_tokens": cfg["max_completion_length"], "repetition_penalty": 1.0,
                            "prompt": "reward.messages", "parser": "reward.parse_answer"}):
        raise ValueError("Invalid prediction configuration or decoding protocol")
    with test.open(encoding="utf-8", newline="") as stream:
        questions = list(csv.DictReader(stream))
    submission = directory / "submission.csv"
    with submission.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "answer"]:
            raise ValueError("Expected id,answer header")
        rows = list(reader)
    traces = [json.loads(line) for line in (directory / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = [r["id"] for r in questions]
    if len(ids) != 600 or len(ids) != len(set(ids)) or stats["predictions"] != len(ids):
        raise ValueError("Expected the 600 official test IDs")
    if len(rows) != len(ids) or len(traces) != len(ids):
        raise ValueError("Missing or extra submission rows or prediction traces")
    for q, row, trace in zip(questions, rows, traces):
        if (list(row) != ["id", "answer"] or q["id"] != row["id"] or q["id"] != trace["id"]
                or q["expression"] != trace.get("expression")
                or not re.fullmatch(r"-?[0-9]+", row["answer"])
                or int(row["answer"]) != trace["prediction"]
                or trace["prediction"] != parse_answer(trace["completion"])):
            raise ValueError(f"CSV, trace or fixed parser mismatch at {q['id']}")
    return {"rows": len(ids), "sha256": hashlib.sha256(submission.read_bytes()).hexdigest(),
            "adapter": cfg["adapter"], "decoding": protocol}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--test", type=Path, default=Path("test.csv"))
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.test), indent=2))
