"""Index local, validated CSVs for explicit review."""

import argparse
import csv
import json
import re
from pathlib import Path

from reward import parse_answer
from .submission import verify

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "runs" / "kaggle_queue"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def register(name, step, val, test):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or step < 1:
        raise ValueError("Use a plain run name and a positive GRPO checkpoint step")
    validation = read(val / "config.json")
    tested = verify(test, ROOT / "test.csv")
    if (validation.get("adapter") != tested["adapter"] or Path(validation["data"]).name != "validation.csv"
            or validation.get("limit") or validation["backend"] != "hf" or validation["max_completion_length"] != 128):
        raise ValueError("Expected full HF validation and test from the same adapter")
    gold = csv_rows(ROOT / "validation.csv")
    traces = [json.loads(line) for line in (val / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    correct = 0
    if len(gold) != 300:
        raise ValueError("Expected 300 validation examples")
    for row, trace in zip(gold, traces, strict=True):
        if row["id"] != trace["id"] or row["expression"] != trace["expression"]:
            raise ValueError("Validation ID or expression mismatch")
        pred = parse_answer(trace["completion"])
        if pred != trace["prediction"]:
            raise ValueError("Saved prediction disagrees with fixed parser")
        correct += pred == int(row["answer"])
    if read(val / "stats.json")["accuracy"]["all"] != correct / 300:
        raise ValueError("Recorded and verified validation scores differ")
    record = {"name": name, "step": step, "correct": correct, "validation": str(val.resolve()),
              "test": str(test.resolve()), "sha256": tested["sha256"],
              "message": f"{name} step {step} val {correct}/300 ({correct/300:.2%})"}
    path = QUEUE / f"{name}-step-{step}.json"
    if path.exists():
        previous = read(path)
        if any(previous[key] != record[key] for key in ("sha256", "correct", "message")):
            raise ValueError("An existing candidate with this name has different evidence")
        return
    write(path, record)


def candidates():
    records = [read(path) for path in QUEUE.glob("*.json")]
    return sorted(records, key=lambda item: (-item["correct"], item["step"], item["name"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    candidate = actions.add_parser("register")
    candidate.add_argument("name")
    candidate.add_argument("step", type=int)
    candidate.add_argument("validation", type=Path)
    candidate.add_argument("test", type=Path)
    actions.add_parser("list")
    args = parser.parse_args()
    QUEUE.mkdir(parents=True, exist_ok=True)
    if args.action == "register":
        register(args.name, args.step, args.validation, args.test)
    else:
        for record in candidates():
            print(f"{record['message']}  SHA-256 {record['sha256']}")


if __name__ == "__main__":
    main()
