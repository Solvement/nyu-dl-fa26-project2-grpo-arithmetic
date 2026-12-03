"""Collate P0 run artifacts into a reproducible validation report.

Expected run layout: ``RUN_ROOT/<run>/{config.json,stats.json,history.json}``,
with prediction runs also containing ``traces.jsonl`` and ``submission.csv``,
profile runs containing ``profile.json``, and training runs optionally
containing ``trainer/checkpoint-N`` directories. ``config.json`` is the
resolved config written by :class:`grpo_arith.runtime.Recorder`; validation
traces must represent the same 300 ``validation.csv`` IDs in every evaluated
run. Put the source ``validation.csv`` and ``train.csv`` at RUN_ROOT or run
this command from the project root. Slurm accounting may be supplied as
``sacct --parsable2`` output with JobID, JobName, State, Elapsed, AllocTRES,
and MaxRSS columns. GPU hours use allocated GPU count times Slurm elapsed.

Usage: ``python -m grpo_arith.p0_report RUN_ROOT OUTPUT_DIR [--slurm FILE]``.
"""
from __future__ import annotations

import argparse
import csv
import json
import operator
import re
from pathlib import Path
from typing import Any
from reward import INVALID


EXPECTED_VALIDATION_ROWS = 300
CURVE_METRICS = (
    ("reward", "Mean reward"),
    ("frac_reward_zero_std", "Zero-variance groups"),
    ("completions/mean_length", "Completion length"),
    ("loss", "Loss"),
)


def _json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path}:{number}: {exc}") from exc
    return rows


def _seconds(value: str) -> float | None:
    """Parse Slurm elapsed forms [days-]HH:MM:SS and HH:MM:SS."""
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d{2}):(\d{2})", value.strip())
    if not match:
        return None
    days, hours, minutes, seconds = match.groups()
    return int(days or 0) * 86400 + int(hours) * 3600 + int(minutes) * 60 + int(seconds)


def _memory_gib(value: str) -> float | None:
    match = re.fullmatch(r"\s*([\d.]+)\s*([KMGTP]?)\s*", value, re.I)
    if not match:
        return None
    number, unit = float(match.group(1)), match.group(2).upper()
    scale = {"": 1, "K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40, "P": 2**50}[unit]
    return number * scale / 2**30


def _gpus(tres: str) -> int | None:
    total = re.search(r"(?:^|,)(?:gres/)?gpu=(\d+)", tres)
    if total:
        return int(total[1])
    matches = re.findall(r"(?:^|,)(?:gres/)?gpu:[^=,]+=(\d+)", tres)
    return sum(map(int, matches)) if matches else None


def _name_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def read_slurm_accounting(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return []
    # sacct --parsable2 is pipe-separated; also accept conventional CSV.
    delimiter = "|" if "|" in lines[0] else ","
    reader = csv.DictReader(lines, delimiter=delimiter)
    entries = []
    for raw in reader:
        row = {str(k).strip(): (v or "").strip().strip("|") for k, v in raw.items() if k}
        elapsed = _seconds(row.get("Elapsed", ""))
        tres = row.get("AllocTRES", "") or row.get("ReqTRES", "")
        gpu_count = _gpus(tres)
        entries.append({
            "job_id": row.get("JobID") or row.get("JobId"),
            "job_name": row.get("JobName"),
            "state": row.get("State"),
            "elapsed": row.get("Elapsed"),
            "elapsed_seconds": elapsed,
            "gpu_count": gpu_count,
            "gpu_hours": (elapsed * gpu_count / 3600) if elapsed is not None and gpu_count is not None else None,
            "max_rss": row.get("MaxRSS") or None,
            "max_rss_gib": _memory_gib(row.get("MaxRSS", "")),
        })
    return entries


def _validation_runs(root: Path) -> list[dict[str, Any]]:
    result = []
    for config_path in sorted(root.rglob("config.json")):
        config = _json(config_path)
        if not isinstance(config, dict) or config.get("stage") != "predict":
            continue
        if Path(str(config.get("data", ""))).name.lower() != "validation.csv":
            continue
        directory = config_path.parent
        stats = _json(directory / "stats.json", {}) or {}
        history = _json(directory / "history.json", []) or []
        traces_path = directory / "traces.jsonl"
        if not traces_path.exists():
            continue
        traces = _read_jsonl(traces_path)
        by_id: dict[str, dict[str, Any]] = {}
        for trace in traces:
            row_id = str(trace.get("id", ""))
            if not row_id or row_id in by_id:
                raise ValueError(f"missing or duplicate validation trace ID in {traces_path}: {row_id!r}")
            if "gold" not in trace or "correct" not in trace:
                raise ValueError(f"validation trace lacks gold/correct evidence: {traces_path} ({row_id})")
            by_id[row_id] = trace
        submission_path = directory / "submission.csv"
        if submission_path.exists():
            submitted = {row["id"]: row["answer"] for row in _csv(submission_path)}
            if set(submitted) != set(by_id):
                raise ValueError(f"submission IDs differ from validation traces in {directory}")
            for row_id, trace in by_id.items():
                if str(trace.get("prediction")) != str(submitted[row_id]):
                    raise ValueError(f"submission prediction does not match trace evidence: {directory} ({row_id})")
        result.append({
            "name": directory.relative_to(root).as_posix(),
            "directory": directory,
            "config": config,
            "stats": stats,
            "history": history,
            "traces": traces,
            "by_id": by_id,
        })
    return result


def _all_runs(root: Path) -> list[dict[str, Any]]:
    """Load recorded run metadata for every stage, not only validation jobs."""
    result = []
    for config_path in sorted(root.rglob("config.json")):
        config = _json(config_path)
        if not isinstance(config, dict):
            continue
        directory = config_path.parent
        result.append({
            "name": directory.relative_to(root).as_posix(), "directory": directory,
            "config": config, "stats": _json(directory / "stats.json", {}) or {},
            "history": _json(directory / "history.json", []) or [],
        })
    return result


def _difficulty_scores(run: dict[str, Any], cohort: set[str]) -> dict[str, Any]:
    if set(run["by_id"]) != cohort:
        raise ValueError(f"validation IDs differ for {run['name']}")
    scores = {}
    for difficulty in ("all", "easy", "medium", "hard"):
        subset = [trace for trace in run["traces"] if difficulty == "all" or str(trace.get("difficulty", "")).lower() == difficulty]
        scores[difficulty] = {
            "correct": sum(bool(row["correct"]) for row in subset),
            "count": len(subset),
            "accuracy": (sum(bool(row["correct"]) for row in subset) / len(subset)) if subset else None,
        }
    return scores


def classify_example(trace: dict[str, Any]) -> str:
    if trace["correct"]:
        return "success"
    if trace["prediction"] == INVALID:
        return "truncation" if trace.get("finish_reason") == "length" else "format"
    operations = {"+": operator.add, "-": operator.sub, "*": operator.mul}
    for left, op, right, result in re.findall(
        r"(-?\d+)\s*([*+\-])\s*(-?\d+)\s*=\s*(-?\d+)", trace.get("completion", "")
    ):
        if operations[op](int(left), int(right)) != int(result):
            return "multiplication step" if op == "*" else "addition/subtraction step"
    return "wrong final answer (manual review)"


def _arm_and_checkpoint(run: dict[str, Any]) -> tuple[str | None, int | None]:
    adapter = str(run["config"].get("adapter", ""))
    match = re.search(r"(?:^|[/\\])(e3|e4a|e4b)(?:[_/\\]|$)", adapter.lower())
    arm = match.group(1) if match else None
    checkpoint = re.search(r"checkpoint[-_](\d+)", adapter.lower())
    return arm, (int(checkpoint.group(1)) if checkpoint else None)


def _checkpoint_selection(runs: list[dict[str, Any]], scores: dict[str, Any]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        arm, checkpoint = _arm_and_checkpoint(run)
        if arm:
            groups.setdefault(arm, []).append({
                "run": run["name"], "checkpoint": checkpoint,
                "accuracy": scores[run["name"]]["all"]["accuracy"],
                "adapter": run["config"].get("adapter"),
            })
    selected = {}
    for arm, candidates in groups.items():
        # Higher validation score wins; checkpoint number breaks ties toward earliest.
        ordered = sorted(candidates, key=lambda item: (
            -(item["accuracy"] if item["accuracy"] is not None else -1),
            item["checkpoint"] if item["checkpoint"] is not None else float("inf"),
            item["run"],
        ))
        selected[arm] = {"selected": ordered[0], "ranking": ordered}
    return selected


def _load_profiles(root: Path) -> tuple[dict[str, list[dict[str, Any]]], str | None]:
    profiles = {}
    for path in sorted(root.rglob("profile.json")):
        config = _json(path.parent / "config.json", {}) or {}
        if config.get("stage") == "profile":
            data = _json(path)
            if isinstance(data, list):
                profiles[path.parent.relative_to(root).as_posix()] = data
    if not profiles:
        return {}, None
    train_path = root / "train.csv"
    if not train_path.exists():
        train_path = Path.cwd() / "train.csv"
    if not train_path.exists():
        return profiles, "Training difficulty labels unavailable (train.csv missing)"
    difficulties = {row["id"]: row.get("difficulty", "unknown") for row in _csv(train_path)}
    for label, values in profiles.items():
        ids = [str(item["id"]) for item in values]
        if len(set(ids)) != len(ids) or set(ids) != set(difficulties):
            raise ValueError(f"{label} does not cover each training ID exactly once")
        for item in values:
            item["difficulty"] = difficulties[str(item["id"])]
    return profiles, None


def _plots(runs: list[dict[str, Any]], profiles: dict[str, list[dict[str, Any]]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(CURVE_METRICS), 1, figsize=(9, 2.5 * len(CURVE_METRICS)), squeeze=False, constrained_layout=True)
    compared = [r for r in runs if r["config"].get("stage") == "grpo" and
                r["name"].split("/")[-1] in {"e3_grpo", "e4a_format", "e4b_random"}]
    for run in compared:
        history = run["history"]
        if not isinstance(history, list):
            continue
        for axis, (key, title) in zip(axes[:, 0], CURVE_METRICS):
            points = [(entry.get("step", index), entry[key]) for index, entry in enumerate(history)
                      if isinstance(entry, dict) and key in entry and isinstance(entry.get(key), (int, float))]
            if points:
                axis.plot([x for x, _ in points], [y for _, y in points], label=run["name"])
            axis.set(xlabel="Optimizer step", ylabel=title)
            if axis.lines:
                axis.legend(fontsize="small")
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)

    panels = profiles or {"E1": []}
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), sharey=True, squeeze=False, constrained_layout=True)
    for axis, (label, rows) in zip(axes[0], panels.items()):
        title = {"e1_profile_pretrained": "Frozen base", "e1_sft_profile": "Selected SFT adapter"}.get(label, label)
        for difficulty in ("easy", "medium", "hard"):
            values = [float(item["p"]) for item in rows if item.get("difficulty") == difficulty]
            if values:
                axis.hist(values, bins=[i / 16 - 1 / 32 for i in range(18)], histtype="step",
                          linewidth=2, label=f"{difficulty} (n={len(values)})")
        axis.set(xlabel="Empirical pass rate", title=title, xlim=(-0.04, 1.04))
        if axis.patches:
            axis.legend()
    axes[0, 0].set_ylabel("Training questions")
    fig.savefig(out / "e1_histogram.png", dpi=150)
    plt.close(fig)


def build_report(run_root: str | Path, output_dir: str | Path, slurm_file: str | Path | None = None) -> dict[str, Any]:
    """Build CSV, JSON, Markdown and PNG report artifacts from a run directory."""
    root, out = Path(run_root).resolve(), Path(output_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"run root is not a directory: {root}")
    out.mkdir(parents=True, exist_ok=True)
    runs = _validation_runs(root)
    if not runs:
        raise ValueError(f"no validation prediction runs with traces.jsonl found under {root}")
    all_runs = _all_runs(root)
    first_ids = set(runs[0]["by_id"])
    if len(first_ids) != EXPECTED_VALIDATION_ROWS:
        raise ValueError(f"expected {EXPECTED_VALIDATION_ROWS} validation IDs, found {len(first_ids)} in {runs[0]['name']}")
    scores = {run["name"]: _difficulty_scores(run, first_ids) for run in runs}
    validation_path = root / "validation.csv"
    if not validation_path.exists():
        validation_path = Path.cwd() / "validation.csv"
    if validation_path.exists():
        source_rows = {row["id"]: row for row in _csv(validation_path)}
        if set(source_rows) != first_ids:
            raise ValueError(f"prediction cohort differs from source validation.csv at {validation_path}")
        for run in runs:
            for row_id, trace in run["by_id"].items():
                source = source_rows[row_id]
                if int(trace["gold"]) != int(source["answer"]):
                    raise ValueError(f"validation gold differs from source data: {run['name']} ({row_id})")
                if str(trace.get("difficulty", "")).lower() != str(source.get("difficulty", "")).lower():
                    raise ValueError(f"validation difficulty differs from source data: {run['name']} ({row_id})")

    slurm = read_slurm_accounting(Path(slurm_file) if slurm_file else None)
    manifest = root / "manifest.tsv"
    run_jobs = {}
    if manifest.is_file():
        with manifest.open(newline="", encoding="utf-8") as stream:
            for job in csv.DictReader(stream, delimiter="\t"):
                parts = job["output"].replace("\\", "/").rstrip("/").split("/")
                if root.name in parts:
                    relative = "/".join(parts[parts.index(root.name) + 1:])
                    if relative:
                        run_jobs[relative] = job["job_id"]

    def allocations(name):
        if name in run_jobs:
            return [entry for entry in slurm if entry["job_id"] == run_jobs[name]]
        return [entry for entry in slurm if "." not in (entry["job_id"] or "")
                and _name_key(entry["job_name"] or "") == _name_key(name)]

    profiles, profile_note = _load_profiles(root)
    report_runs = []
    score_rows = []
    examples = []
    for run in runs:
        stats, config = run["stats"], run["config"]
        score = scores[run["name"]]
        hours = (float(stats["seconds"]) / 3600) if isinstance(stats.get("seconds"), (int, float)) else None
        arm, checkpoint = _arm_and_checkpoint(run)
        report_runs.append({
            "run": run["name"], "scores": score, "seed": stats.get("seed", config.get("seed")),
            "parameters": {key: stats.get(key) for key in ("trainable_parameters", "adapter_parameters", "active_trainable_parameters", "frozen_parameters") if key in stats},
            "hyperparameters": {key: config.get(key) for key in ("lr", "learning_rate", "steps", "num_generations", "temperature", "beta", "loss_type", "reward", "process_weight", "batch_size", "grad_accum", "max_completion_length", "backend") if key in config},
            "gpu": stats.get("gpu"), "peak_allocated_gib": stats.get("peak_allocated_gib"),
            "wall_seconds": stats.get("seconds"), "wall_hours": hours,
            "slurm_gpu_hours": None, "slurm_max_rss": None,
            "arm": arm, "checkpoint": checkpoint,
        })
        score_rows.append({"run": run["name"], "n": 300, **{difficulty: score[difficulty]["accuracy"] for difficulty in ("all", "easy", "medium", "hard")}, **{f"{d}_correct": score[d]["correct"] for d in ("all", "easy", "medium", "hard")}})

    # One compact set of examples from the strongest recorded validation run.
    # This is selection for illustration only; correctness is always trace-derived.
    def example_rank(run):
        arm, step = _arm_and_checkpoint(run)
        return (-scores[run["name"]]["all"]["correct"], step is None,
                step if step is not None else 0, arm or "", run["name"])

    example_run = min(runs, key=example_rank)
    ranked = sorted(example_run["traces"], key=lambda item: str(item["id"]))
    for correct in (True, False):
        pool = [item for item in ranked if bool(item["correct"]) is correct]
        strata = ("easy", "medium", "hard") if correct else ()
        picked = []
        for difficulty in strata:
            match = next((item for item in pool if item.get("difficulty") == difficulty), None)
            if match is not None:
                picked.append(match)
        picked.extend([item for item in pool if item not in picked][:5 - len(picked)])
        for item in picked:
            examples.append({"run": example_run["name"], "result": "success" if correct else "failure", "id": item["id"], "difficulty": item.get("difficulty"), "expression": item.get("expression"), "gold": item.get("gold"), "prediction": item.get("prediction"), "completion": item.get("completion"), "correct": bool(item["correct"]), "error_type": classify_example(item), "finish_reason": item.get("finish_reason")})

    for record in report_runs:
        matches = allocations(record["run"])
        if matches:
            record["slurm_gpu_hours"] = sum(entry["gpu_hours"] or 0 for entry in matches) or None
            record["slurm_max_rss"] = max((entry["max_rss_gib"] for entry in matches if entry["max_rss_gib"] is not None), default=None)

    experiments = []
    for run in all_runs:
        config, stats = run["config"], run["stats"]
        matches = allocations(run["name"])
        experiments.append({
            "run": run["name"], "stage": config.get("stage"),
            "seed": stats.get("seed", config.get("seed")),
            "parameters": {key: stats.get(key) for key in ("trainable_parameters", "adapter_parameters", "active_trainable_parameters", "frozen_parameters") if key in stats},
            "hyperparameters": {key: value for key, value in config.items() if key not in {"extends", "output_dir", "adapter", "profile_path", "data"}},
            "gpu": stats.get("gpu"), "peak_allocated_gib": stats.get("peak_allocated_gib"),
            "wall_seconds": stats.get("seconds"),
            "wall_hours": float(stats["seconds"]) / 3600 if isinstance(stats.get("seconds"), (int, float)) else None,
            "slurm_gpu_hours": sum(entry["gpu_hours"] or 0 for entry in matches) or None,
            "slurm_max_rss_gib": max((entry["max_rss_gib"] for entry in matches if entry["max_rss_gib"] is not None), default=None),
            "history_points": len(run["history"]) if isinstance(run["history"], list) else 0,
        })

    selection = _checkpoint_selection(runs, scores)
    evaluated = {item["run"]: item for item in report_runs}
    resource = {item["run"]: item for item in experiments}
    arms = [("Frozen base", "e0_base", "e0_base"), ("Starter GRPO", "e0_starter", "e0_starter_val"),
            ("SFT 1 epoch", "e2_sft", "e2_sft_val"), ("SFT 2 epochs", "e2_sft2", "e2_sft2_val")]
    for key, label, train in (("e3", "E3 exact", "e3_grpo"), ("e4a", "E4a format", "e4a_format"),
                              ("e4b", "E4b random", "e4b_random")):
        if key in selection:
            arms.append((label, train, selection[key]["selected"]["run"]))
    comparison = []
    for label, train_name, eval_name in arms:
        if train_name not in resource or eval_name not in evaluated:
            continue
        train, evaluation = resource[train_name], evaluated[eval_name]
        comparison.append({"arm": label, "stage": train_name, "evaluation": eval_name,
                           "checkpoint": evaluation["checkpoint"], "scores": evaluation["scores"],
                           "parameters": train["parameters"].get("trainable_parameters"),
                           "gpu": train["gpu"], "wall_seconds": train["wall_seconds"],
                           "peak_allocated_gib": train["peak_allocated_gib"],
                           "stage_gpu_hours": train["slurm_gpu_hours"],
                           "selected_eval_gpu_hours": evaluation["slurm_gpu_hours"] if train_name != eval_name else 0})
    data = {
        "validation_count": EXPECTED_VALIDATION_ROWS,
        "validation_ids": sorted(first_ids),
        "runs": report_runs,
        "experiments": experiments,
        "checkpoint_selection": selection,
        "comparison": comparison,
        "slurm_accounting": slurm,
        "profile_rows": sum(len(rows) for rows in profiles.values()),
        "profiles": {label: {
            difficulty: {"count": len(group), "mean_p": sum(r["p"] for r in group) / len(group),
                         "zero": sum(r["p"] == 0 for r in group), "perfect": sum(r["p"] == 1 for r in group)}
            for difficulty in ("all", "easy", "medium", "hard")
            if (group := [r for r in rows if difficulty == "all" or r.get("difficulty") == difficulty])
        } for label, rows in profiles.items()},
        "profile_note": profile_note,
    }
    (out / "report.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "validation_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(score_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(score_rows)
    with (out / "representative_examples.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["run", "result", "id", "difficulty", "expression", "gold", "prediction", "completion", "correct", "error_type", "finish_reason"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(examples)
    _plots(all_runs, profiles, out)

    lines = ["# P0 results", "", f"All scores use the same {EXPECTED_VALIDATION_ROWS} validation IDs.",
             "", "| Model | Checkpoint | All | Easy | Medium | Hard | Trainable params | GPU | Stage seconds | Peak GiB | Stage GPU-hours | Selected eval GPU-hours |",
             "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for row in comparison:
        metrics = [f"{row['scores'][d]['accuracy']:.1%}" for d in ("all", "easy", "medium", "hard")]
        def fmt(value, digits):
            return f"{value:.{digits}f}" if value is not None else "pending"
        cells = [row["arm"], str(row["checkpoint"] or "final"), *metrics, str(row["parameters"]), str(row["gpu"]),
                 fmt(row["wall_seconds"], 1), fmt(row["peak_allocated_gib"], 2), fmt(row["stage_gpu_hours"], 4),
                 fmt(row["selected_eval_gpu_hours"], 4)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "The frozen-base stage is inference. Each trained arm reports its own training job and the selected checkpoint's evaluation separately. Shared profiling, warm starts and other checkpoint evaluations are listed individually in the accounting records.",
              "", "## All checkpoint evaluations", "", "| Run | All | Easy | Medium | Hard | GPU | Peak allocated GiB | Wall hours | Slurm GPU hours |", "|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for item in report_runs:
        sc = item["scores"]
        cells = [f"{sc[d]['accuracy']:.3f}" if sc[d]["accuracy"] is not None else "n/a" for d in ("all", "easy", "medium", "hard")]
        lines.append(f"| {item['run']} | {' | '.join(cells)} | {item['gpu'] or 'n/a'} | {item['peak_allocated_gib'] if item['peak_allocated_gib'] is not None else 'n/a'} | {item['wall_hours'] if item['wall_hours'] is not None else 'n/a'} | {item['slurm_gpu_hours'] if item['slurm_gpu_hours'] is not None else 'n/a'} |")
    lines += ["", "Ties in validation exact match favor the earliest numbered checkpoint. See `checkpoint_selection` in `report.json`.", "", f"`representative_examples.csv` contains up to five successes and five failures from {example_run['name']}, with their completions and stop reasons. Errors without an explicit wrong equation or a parsing failure need manual review.", "", "See `training_curves.png` and `e1_histogram.png`."]
    if profile_note:
        lines.append(f"\n{profile_note}")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--slurm", type=Path, help="optional sacct --parsable2 accounting file")
    args = parser.parse_args()
    data = build_report(args.run_root, args.output_dir, args.slurm)
    print(f"Wrote P0 report for {len(data['runs'])} validation run(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
