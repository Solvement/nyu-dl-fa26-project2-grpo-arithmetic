#!/usr/bin/env python3
"""Run and compare the short one-GPU HPC smoke workflow."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
RUN_ID = os.environ.get("SLURM_JOB_ID") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
ROOT = PROJECT / "runs" / "hpc_smoke" / RUN_ID
SUMMARY_PATH = ROOT / "summary.json"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_stage(name: str, command: list[str], *, vllm: bool = False) -> dict:
    stage_dir = ROOT / name
    stage_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if vllm:
        # TRL 0.18.1 colocate uses vLLM's v0 engine for adapter synchronization.
        env["VLLM_USE_V1"] = "0"
    with (stage_dir / "stdout.log").open("w", encoding="utf-8") as stdout, \
            (stage_dir / "stderr.log").open("w", encoding="utf-8") as stderr:
        stdout.write("Command: " + " ".join(command) + "\n")
        stdout.flush()
        completed = subprocess.run(command, cwd=PROJECT, env=env, stdout=stdout, stderr=stderr, check=False)
    result = {"status": "succeeded" if completed.returncode == 0 else "failed",
              "returncode": completed.returncode, "command": command,
              "stdout_log": str(stage_dir / "stdout.log"), "stderr_log": str(stage_dir / "stderr.log")}
    stats_path = stage_dir / "stats.json"
    if completed.returncode == 0 and stats_path.is_file():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        seconds = float(stats.get("seconds", 0))
        stage_config = json.loads((stage_dir / "config.json").read_text(encoding="utf-8"))
        steps = int(stage_config.get("steps", 0))
        history = json.loads((stage_dir / "history.json").read_text(encoding="utf-8"))
        train_seconds = next((entry["train_runtime"] for entry in reversed(history) if entry.get("train_runtime")), None)
        result.update({"seconds": seconds, "steps": steps,
                       "end_to_end_steps_per_min": steps * 60 / seconds if steps and seconds > 0 else None,
                       "steps_per_min": steps * 60 / train_seconds if steps and train_seconds else None,
                       "stats": str(stats_path)})
    return result


def read_traces(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=False)
    summary: dict = {
        "run_id": RUN_ID,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_rows": 50,
        "stages": {},
        "training_steps_per_min": {},
        "comparison": {"status": "not_run"},
        "fallbacks": [],
    }
    try:
        sft_dir = ROOT / "sft"
        result = run_stage("sft", [sys.executable, "-m", "grpo_arith", "--config", "configs/smoke_sft.json",
                                    "--steps", "5", "--output-dir", str(sft_dir)])
        summary["stages"]["sft"] = result
        if result["status"] != "succeeded":
            raise RuntimeError("5-step SFT failed; see sft/stderr.log")
        sft_adapter = sft_dir / "adapter"

        grpo_common = [sys.executable, "-m", "grpo_arith", "--config", "configs/smoke_grpo.json",
                       "--steps", "5", "--batch-size", "2", "--adapter", str(sft_adapter)]
        hf_dir = ROOT / "grpo_hf"
        hf = run_stage("grpo_hf", [*grpo_common, "--output-dir", str(hf_dir), "--no-use-vllm"])
        summary["stages"]["grpo_hf"] = hf
        if hf["status"] != "succeeded":
            raise RuntimeError("5-step HF GRPO failed; see grpo_hf/stderr.log")
        summary["training_steps_per_min"]["hf"] = hf.get("steps_per_min")

        vllm_dir = ROOT / "grpo_vllm"
        vllm = run_stage("grpo_vllm", ["torchrun", "--standalone", "--nproc_per_node=1", "-m", "grpo_arith",
                                        "--config", "configs/smoke_grpo.json", "--steps", "5", "--batch-size", "2",
                                        "--adapter", str(sft_adapter), "--output-dir", str(vllm_dir), "--use-vllm"], vllm=True)
        summary["stages"]["grpo_vllm"] = vllm
        if vllm["status"] == "succeeded":
            summary["training_steps_per_min"]["vllm"] = vllm.get("steps_per_min")
            compare_adapter = vllm_dir / "adapter"
        else:
            summary["fallbacks"].append({"from": "vLLM GRPO", "to": "grpo_hf",
                                         "returncode": vllm["returncode"], "stderr_log": vllm["stderr_log"]})
            compare_adapter = hf_dir / "adapter"

        eval_base = [sys.executable, "-m", "grpo_arith", "--config", "configs/e0_base.json",
                     "--limit", "50", "--batch-size", "4", "--adapter", str(compare_adapter)]
        hf_eval_dir = ROOT / "eval_hf"
        hf_eval = run_stage("eval_hf", [*eval_base, "--backend", "hf", "--output-dir", str(hf_eval_dir)])
        summary["stages"]["eval_hf"] = hf_eval
        if hf_eval["status"] != "succeeded":
            raise RuntimeError("HF comparison inference failed; see eval_hf/stderr.log")

        vllm_eval_dir = ROOT / "eval_vllm"
        vllm_eval = run_stage("eval_vllm", [*eval_base, "--backend", "vllm", "--output-dir", str(vllm_eval_dir)], vllm=True)
        summary["stages"]["eval_vllm"] = vllm_eval
        if vllm_eval["status"] != "succeeded":
            # Inference fallback is explicit; retain the failed vLLM logs and
            # point at the already completed HF result for the fallback output.
            summary["fallbacks"].append({"from": "vLLM inference", "to": "HF inference",
                                          "reason": str(vllm_eval["returncode"]), "result": str(hf_eval_dir)})
            summary["comparison"] = {"status": "vllm_inference_failed", "adapter": str(compare_adapter),
                                      "hf_result": str(hf_eval_dir)}
        else:
            hf_rows = read_traces(hf_eval_dir / "traces.jsonl")
            vllm_rows = read_traces(vllm_eval_dir / "traces.jsonl")
            if len(hf_rows) != 50 or [row["id"] for row in hf_rows] != [row["id"] for row in vllm_rows]:
                raise RuntimeError("HF and vLLM inference returned different validation IDs/order")
            aligned = []
            for hf_row, vllm_row in zip(hf_rows, vllm_rows, strict=True):
                aligned.append({"id": hf_row["id"], "expression": hf_row.get("expression"),
                                "hf_completion": hf_row["completion"], "vllm_completion": vllm_row["completion"],
                                "hf_answer": hf_row["prediction"], "vllm_answer": vllm_row["prediction"],
                                "completion_text_agrees": hf_row["completion"] == vllm_row["completion"],
                                "parsed_answer_agrees": hf_row["prediction"] == vllm_row["prediction"]})
            count = len(aligned)
            summary["comparison"] = {
                "status": "succeeded", "adapter": str(compare_adapter), "rows": count,
                "hf_rows_per_min": count * 60 / hf_eval["seconds"] if hf_eval.get("seconds", 0) > 0 else None,
                "vllm_rows_per_min": count * 60 / vllm_eval["seconds"] if vllm_eval.get("seconds", 0) > 0 else None,
                "completion_text_agreements": sum(row["completion_text_agrees"] for row in aligned),
                "parsed_answer_agreements": sum(row["parsed_answer_agrees"] for row in aligned),
                "aligned_results": aligned,
            }
        summary["status"] = "succeeded"
        summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(SUMMARY_PATH, summary)
        print(f"Smoke summary: {SUMMARY_PATH}", flush=True)
        return 0
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(SUMMARY_PATH, summary)
        print(f"ERROR: {exc}; summary: {SUMMARY_PATH}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
