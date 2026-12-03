#!/usr/bin/env python3
"""Select/rank validation-only checkpoints produced by the P0 launcher."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def score(run: Path, validation: Path) -> float:
    stats_path = run / "stats.json"
    if not stats_path.is_file():
        raise SystemExit(f"missing validation stats: {stats_path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    if stats.get("stage") != "predict":
        raise SystemExit(f"{stats_path}: expected a prediction run")
    config_path = run / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"missing effective evaluation config: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("stage") != "predict" or Path(config.get("data", "")).name != "validation.csv":
        raise SystemExit(f"{config_path}: evaluation must use validation.csv")
    if (config.get("seed") != 42 or config.get("backend") != "hf"
            or config.get("batch_size") != 8 or config.get("max_completion_length") != 128):
        raise SystemExit(f"{config_path}: evaluation must use e0_base's seed and HF greedy settings")
    with validation.open(newline="", encoding="utf-8") as stream:
        expected_ids = [row["id"] for row in csv.DictReader(stream)]
    if len(expected_ids) != len(set(expected_ids)):
        raise SystemExit(f"{validation}: official validation IDs are not unique")
    traces_path = run / "traces.jsonl"
    if not traces_path.is_file():
        raise SystemExit(f"missing validation traces: {traces_path}")
    traces = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines() if line]
    actual_ids = [row.get("id") for row in traces]
    if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(expected_ids):
        raise SystemExit(f"{traces_path}: IDs do not exactly match {validation}")
    if stats.get("predictions") != len(expected_ids) or len(actual_ids) != len(expected_ids):
        raise SystemExit(f"{stats_path}: expected all {len(expected_ids)} validation rows")
    accuracy = stats.get("accuracy") or {}
    result = accuracy.get("all")
    if not isinstance(result, (int, float)):
        raise SystemExit(f"{stats_path}: missing all-row validation accuracy")
    return float(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    select = sub.add_parser("select-sft", help="choose 1/2 epoch SFT; ties choose 1")
    select.add_argument("--one", type=Path, required=True)
    select.add_argument("--two", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    rank = sub.add_parser("rank", help="retain ranked GRPO validation options")
    rank.add_argument("--output", type=Path, required=True)
    rank.add_argument("--validation", type=Path, required=True)
    rank.add_argument("--candidate", action="append", required=True, metavar="NAME=DIR")
    select.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "select-sft":
        one_score, two_score = score(args.one, args.validation), score(args.two, args.validation)
        chosen = "e2_sft" if one_score >= two_score else "e2_sft2"
        record = {
            "selection_metric": "exact_match_accuracy_all_300_validation_rows",
            "tie_break": "e2_sft (1 epoch)",
            "selected": chosen,
            "options": {"e2_sft": {"score": one_score, "validation_dir": str(args.one)},
                        "e2_sft2": {"score": two_score, "validation_dir": str(args.two)}},
        }
    else:
        options = []
        for raw in args.candidate:
            name, sep, directory = raw.partition("=")
            if not sep or not name or not directory:
                raise SystemExit(f"invalid candidate {raw!r}; expected NAME=DIR")
            path = Path(directory)
            options.append({"name": name, "validation_dir": directory,
                            "score": score(path, args.validation), "checkpoint": str(path.parent)})
        def checkpoint_number(option):
            match = re.search(r"checkpoint-(\d+)", option["name"])
            return int(match.group(1)) if match else 2**63 - 1
        options.sort(key=lambda item: (-item["score"], checkpoint_number(item), item["name"]))
        record = {"selection_metric": "exact_match_accuracy_all_300_validation_rows",
                  "options": options}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if args.mode == "select-sft":
        print(chosen)
    else:
        for option in options:
            print(f"{option['name']}\t{option['score']:.8f}")


if __name__ == "__main__":
    main()
