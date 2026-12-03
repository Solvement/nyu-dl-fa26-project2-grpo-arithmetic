"""Train-only row loading and deterministic curriculum expansion."""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path


_DATA_DIR = Path(__file__).resolve().parent.parent
_TRAIN_PATH = _DATA_DIR / "train.csv"


def load_train_rows() -> list[dict[str, str]]:
    """Load the sole permitted training split, preserving its CSV fields."""
    with _TRAIN_PATH.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"id", "expression", "difficulty", "answer"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{_TRAIN_PATH} is missing required training columns")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("train.csv contains duplicate ids")
    return rows


def _read_profile(profile_path: str | Path) -> dict[str, dict]:
    try:
        profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read profile JSON: {exc}") from exc
    if not isinstance(profile, list):
        raise ValueError("profile must be a JSON array")
    parsed: dict[str, dict] = {}
    for item in profile:
        if not isinstance(item, dict) or set(item) != {"id", "expression", "p", "k", "correct"}:
            raise ValueError("each profile entry must contain id, expression, p, k, correct")
        row_id = item["id"]
        if not isinstance(row_id, str) or row_id in parsed:
            raise ValueError("profile ids must be unique strings")
        p, k, correct = item["p"], item["k"], item["correct"]
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError(f"invalid pass rate for {row_id}")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"invalid sample count for {row_id}")
        if isinstance(correct, bool) or not isinstance(correct, int) or not 0 <= correct <= k:
            raise ValueError(f"invalid correct count for {row_id}")
        if not math.isclose(p, correct / k, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"pass rate does not match correct/k for {row_id}")
        parsed[row_id] = item
    return parsed


def training_rows(profile_path: str | Path | None = None, seed: int = 42) -> list[dict[str, str]]:
    """Return train rows, applying the specified deterministic profile weights.

    Keep a seeded 10% sample of p=1 rows once, drop the rest, and double rows
    with 0.1 <= p <= 0.9. Other rows occur once. Rows are never sourced from
    validation or test files.
    """
    rows = load_train_rows()
    if profile_path is None:
        return rows
    profile = _read_profile(profile_path)
    by_id = {row["id"]: row for row in rows}
    if set(profile) != set(by_id):
        missing, extra = set(by_id) - set(profile), set(profile) - set(by_id)
        raise ValueError(f"profile must cover train.csv exactly (missing={len(missing)}, extra={len(extra)})")
    for row_id, stats in profile.items():
        if stats["expression"] != by_id[row_id]["expression"]:
            raise ValueError(f"profile expression mismatch for {row_id}")

    perfect = [row["id"] for row in rows if profile[row["id"]]["p"] == 1]
    retained_n = math.ceil(len(perfect) * 0.10) if perfect else 0
    retained_perfect = set(random.Random(seed).sample(perfect, retained_n))
    expanded: list[dict[str, str]] = []
    for row in rows:
        stat = profile[row["id"]]
        if stat["p"] == 1 and row["id"] not in retained_perfect:
            continue
        repeat = 2 if 0.1 <= stat["p"] <= 0.9 else 1
        expanded.extend([dict(row) for _ in range(repeat)])
    return expanded
