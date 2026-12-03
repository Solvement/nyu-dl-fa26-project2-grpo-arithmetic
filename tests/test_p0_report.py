import csv
import json
from pathlib import Path

import pytest

from grpo_arith.p0_report import build_report, classify_example, read_slurm_accounting
from reward import INVALID


@pytest.mark.parametrize(("prediction", "completion", "stop", "expected"), [
    (INVALID, "10 * 5 =", "length", "truncation"),
    (INVALID, "fifty", "stop", "format"),
    (45, "10 * 5 = 45\nFINAL: 45", "stop", "multiplication step"),
    (45, "40 + 10 = 45\nFINAL: 45", "stop", "addition/subtraction step"),
    (45, "FINAL: 45", "stop", "wrong final answer (manual review)"),
])
def test_error_review_uses_observed_evidence(prediction, completion, stop, expected):
    assert classify_example({"correct": False, "prediction": prediction, "completion": completion,
                             "finish_reason": stop}) == expected


def _write_json(path: Path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _make_validation_run(root: Path, name: str, adapter: str, correct_ids: set[str], ids=None):
    directory = root / name
    directory.mkdir(parents=True)
    _write_json(directory / "config.json", {
        "stage": "predict", "data": "validation.csv", "adapter": adapter,
        "seed": 9, "backend": "hf", "max_completion_length": 128,
    })
    _write_json(directory / "stats.json", {
        "stage": "predict", "seed": 9, "seconds": 3600, "gpu": "A100",
        "peak_allocated_gib": 12.5, "trainable_parameters": 964608,
    })
    _write_json(directory / "history.json", [{"stage": "predict", "accuracy": 0.5}])
    ids = ids or [f"validation_{i:04d}" for i in range(300)]
    validation_path = root / "validation.csv"
    if not validation_path.exists():
        with validation_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "expression", "difficulty", "answer"])
            writer.writeheader()
            for index, row_id in enumerate(ids):
                writer.writerow({"id": row_id, "expression": f"{index} + 1", "difficulty": ("easy", "medium", "hard")[index % 3], "answer": index + 1})
    with (directory / "traces.jsonl").open("w", encoding="utf-8") as stream:
        for index, row_id in enumerate(ids):
            difficulty = ("easy", "medium", "hard")[index % 3]
            correct = row_id in correct_ids
            stream.write(json.dumps({
                "id": row_id, "expression": f"{index} + 1", "difficulty": difficulty,
                "gold": index + 1, "prediction": index + 1 if correct else -1,
                "correct": correct, "completion": f"work for {row_id}\nFINAL: {index + 1}",
            }) + "\n")


def test_builds_report_and_selects_earliest_checkpoint_on_tie(tmp_path):
    root, out = tmp_path / "runs", tmp_path / "report"
    root.mkdir()
    correct = {f"validation_{i:04d}" for i in range(150)}
    _make_validation_run(root, "e3_step50_val", "runs/e3_grpo/trainer/checkpoint-50", correct)
    _make_validation_run(root, "e3_step100_val", "runs/e3_grpo/trainer/checkpoint-100", correct)
    _make_validation_run(root, "e4a_val", "runs/e4a_format/adapter", set())

    (root / "train.csv").write_text("id,expression,difficulty,answer\ntrain_1,1 + 1,easy,2\ntrain_2,2 + 2,hard,4\n", encoding="utf-8")
    profile_dir = root / "e1"
    profile_dir.mkdir()
    _write_json(profile_dir / "config.json", {"stage": "profile"})
    _write_json(profile_dir / "stats.json", {"stage": "profile", "seconds": 10})
    _write_json(profile_dir / "history.json", [])
    _write_json(profile_dir / "profile.json", [
        {"id": "train_1", "p": 0.25, "k": 4, "correct": 1},
        {"id": "train_2", "p": 0.75, "k": 4, "correct": 3},
    ])
    second_profile = root / "e1_sft_profile"
    second_profile.mkdir()
    _write_json(second_profile / "config.json", {"stage": "profile"})
    _write_json(second_profile / "profile.json", [
        {"id": "train_1", "p": 1, "k": 4, "correct": 4},
        {"id": "train_2", "p": 1, "k": 4, "correct": 4},
    ])
    train = root / "e3_grpo"
    train.mkdir()
    _write_json(train / "config.json", {"stage": "grpo", "lr": 1e-5, "steps": 100})
    _write_json(train / "stats.json", {"stage": "grpo", "seconds": 7200, "trainable_parameters": 964608})
    _write_json(train / "history.json", [{"step": 1, "reward": 0.1}, {"step": 2, "reward": 0.3}])

    slurm_file = tmp_path / "sacct.txt"
    slurm_file.write_text("JobID|JobName|State|Elapsed|AllocTRES|MaxRSS|\n1|e3_grpo|COMPLETED|01:30:00|cpu=4,gres/gpu=1|10G|\n", encoding="utf-8")
    data = build_report(root, out, slurm_file)

    assert data["validation_count"] == 300
    assert data["checkpoint_selection"]["e3"]["selected"]["checkpoint"] == 50
    assert data["runs"][0]["scores"]["all"]["count"] == 300
    assert data["runs"][0]["peak_allocated_gib"] == 12.5
    assert data["slurm_accounting"][0]["gpu_hours"] == 1.5
    assert data["profile_rows"] == 4
    assert data["profiles"]["e1"]["hard"]["mean_p"] == 0.75
    assert data["profiles"]["e1_sft_profile"]["all"]["perfect"] == 2
    with (out / "representative_examples.csv").open(encoding="utf-8") as stream:
        examples = list(csv.DictReader(stream))
    assert len(examples) == 10
    assert {row["run"] for row in examples} == {"e3_step50_val"}
    assert {row["difficulty"] for row in examples if row["result"] == "success"} == {"easy", "medium", "hard"}
    assert (out / "training_curves.png").exists()
    assert (out / "e1_histogram.png").exists()
    assert (out / "report.md").exists()


def test_rejects_validation_runs_with_different_ids(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    ids = [f"validation_{i:04d}" for i in range(300)]
    _make_validation_run(root, "one", "runs/e3_grpo/adapter", set(), ids)
    other_ids = ids.copy()
    other_ids[-1] = "different_id"
    _make_validation_run(root, "two", "runs/e4a_format/adapter", set(), other_ids)
    with pytest.raises(ValueError, match="validation IDs differ"):
        build_report(root, tmp_path / "report")


def test_parses_sacct_gpu_hours_and_memory(tmp_path):
    path = tmp_path / "sacct.csv"
    path.write_text('JobID,JobName,State,Elapsed,AllocTRES,MaxRSS\n7,trial,COMPLETED,1-02:03:04,"gres/gpu=2,gres/gpu:a100=2",2048M\n', encoding="utf-8")
    entry = read_slurm_accounting(path)[0]
    assert entry["gpu_count"] == 2
    assert entry["gpu_hours"] == pytest.approx((26 * 3600 + 3 * 60 + 4) * 2 / 3600)
    assert entry["max_rss_gib"] == pytest.approx(2)
