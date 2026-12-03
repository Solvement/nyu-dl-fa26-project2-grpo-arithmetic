import ast
import csv
import json
import operator
import re
from collections import Counter
from pathlib import Path

import pytest

from grpo_arith.data import load_train_rows, training_rows
from grpo_arith.traces import trace_for_row


ROOT = Path(__file__).resolve().parents[1]


def _rows(filename):
    with (ROOT / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _canonical(expression):
    return ast.dump(ast.parse(expression, mode="eval"), annotate_fields=False, include_attributes=False)


def test_loader_reads_train_only_and_trace_is_correct():
    rows = load_train_rows()
    assert len(rows) == 1800
    assert {row["id"].split("_")[0] for row in rows} == {"train"}
    for row in rows:
        trace = trace_for_row(row)
        assert trace.endswith(f"FINAL: {row['answer']}")
        for line in trace.splitlines()[:-1]:
            match = re.fullmatch(r"(-?\d+) ([+*\-]) (-?\d+) = (-?\d+)", line)
            assert match, (row["id"], line)
            left, symbol, right, result = match.groups()
            operation = {"+": operator.add, "-": operator.sub, "*": operator.mul}[symbol]
            assert operation(int(left), int(right)) == int(result), (row["id"], line)


def test_trace_rejects_non_train_or_modified_rows():
    with pytest.raises(ValueError):
        trace_for_row({"id": "validation_0000", "expression": "69 - 41"})
    row = load_train_rows()[0]
    with pytest.raises(ValueError):
        trace_for_row({"id": row["id"], "expression": "1 + 1"})
    with pytest.raises(ValueError):
        trace_for_row({**row, "answer": "-999999"})


def test_split_canonical_expressions_are_disjoint():
    expressions = [{_canonical(row["expression"]) for row in _rows(name)} for name in ("train.csv", "validation.csv", "test.csv")]
    assert not expressions[0] & expressions[1]
    assert not expressions[0] & expressions[2]
    assert not expressions[1] & expressions[2]


def test_profile_integrity_and_deterministic_reweighting(tmp_path):
    rows = load_train_rows()
    profile = []
    for i, row in enumerate(rows):
        p, k, correct = (1.0, 4, 4) if i < 100 else ((0.5, 4, 2) if i < 200 else (0.0, 4, 0))
        profile.append({"id": row["id"], "expression": row["expression"], "p": p, "k": k, "correct": correct})
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    weighted = training_rows(path, seed=17)
    weighted_again = training_rows(path, seed=17)
    assert [row["id"] for row in weighted] == [row["id"] for row in weighted_again]
    counts = Counter(row["id"] for row in weighted)
    assert sum(counts[row["id"]] == 1 for row in rows[:100]) == 10
    assert sum(counts[row["id"]] == 0 for row in rows[:100]) == 90
    assert all(counts[row["id"]] == 2 for row in rows[100:200])
    assert all(counts[row["id"]] == 1 for row in rows[200:])
    assert set(counts).issubset({row["id"] for row in rows})
    profile[0]["expression"] = "not the train expression"
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="expression mismatch"):
        training_rows(path)


def test_two_digit_multiplication_is_split_into_partial_products():
    row = next(row for row in load_train_rows() if row["expression"] == "76 * 92 - 36")
    trace = trace_for_row(row)
    assert "76 * 90 = 6840" in trace
    assert "76 * 2 = 152" in trace
    assert "6840 + 152 = 6992" in trace
    assert "6992 - 36 = 6956" in trace
    assert "76 * 92 =" not in trace


def test_exact_tens_use_a_single_product():
    row = next(row for row in load_train_rows() if row["expression"] == "33 * 50 - 83")
    assert trace_for_row(row) == "33 * 50 = 1650\n1650 - 83 = 1567\nFINAL: 1567"

def test_all_traces_fit_official_tokenizer_limit():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    assert max(len(tokenizer.encode(trace_for_row(row), add_special_tokens=False)) for row in load_train_rows()) <= 80
