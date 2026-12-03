import csv
import json
from pathlib import Path

import pytest

from grpo_arith.submission import verify


def test_submission_verifies_order_and_decoded_answers(tmp_path):
    source = Path(__file__).resolve().parents[1] / "test.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        questions = list(csv.DictReader(stream))
    config = {"stage": "predict", "adapter": "example", "data": "test.csv", "max_completion_length": 128}
    decoding = {"mode": "greedy", "completions_per_question": 1, "max_new_tokens": 128,
                "repetition_penalty": 1.0, "prompt": "reward.messages", "parser": "reward.parse_answer"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "stats.json").write_text(json.dumps({"decoding": decoding, "active_trainable_parameters": 0,
                                                    "adapter_parameters": 964608, "predictions": len(questions)}))
    traces = [dict(id=q["id"], expression=q["expression"], completion="FINAL: 0", prediction=0) for q in questions]
    (tmp_path / "traces.jsonl").write_text("\n".join(map(json.dumps, traces)), encoding="utf-8")
    rows = [f"{q['id']},0" for q in questions]
    output = tmp_path / "submission.csv"
    output.write_text("\n".join(["id,answer", *rows]))
    assert verify(tmp_path, source)["rows"] == 600
    output.write_text("\n".join(["id,answer", *reversed(rows)]))
    with pytest.raises(ValueError, match="mismatch"):
        verify(tmp_path, source)
    rows[0] = rows[0][:-1] + "9"
    output.write_text("\n".join(["id,answer", *rows]))
    with pytest.raises(ValueError, match="mismatch"):
        verify(tmp_path, source)
