"""Deterministic short arithmetic traces for canonical training rows."""

from __future__ import annotations

import ast
import csv
import operator
from functools import lru_cache
from pathlib import Path


_TRAIN_PATH = Path(__file__).resolve().parent.parent / "train.csv"
_OPS = {ast.Add: (operator.add, "+"), ast.Sub: (operator.sub, "-"), ast.Mult: (operator.mul, "*")}


def _eval_node(node: ast.AST, steps: list[str]) -> tuple[int, str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value, str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value, _ = _eval_node(node.operand, steps)
        return -value, str(-value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, left_text = _eval_node(node.left, steps)
        right, right_text = _eval_node(node.right, steps)
        fn, symbol = _OPS[type(node.op)]
        if isinstance(node.op, ast.Mult) and 10 <= right <= 99 and right % 10:
            value = _append_operation(left, right, steps)
        else:
            value = fn(left, right)
            steps.append(f"{left_text} {symbol} {right_text} = {value}")
        return value, str(value)
    raise ValueError("expression contains an unsupported arithmetic operation")


@lru_cache(maxsize=1)
def _canonical_train_rows() -> dict[str, dict[str, str]]:
    with _TRAIN_PATH.open(newline="", encoding="utf-8") as stream:
        return {row["id"]: row for row in csv.DictReader(stream)}


def _append_operation(left: int, right: int, steps: list[str]) -> int:
    """Apply one supported operation, splitting two-digit multiplication."""
    if 10 <= right <= 99:
        tens, units = right // 10 * 10, right % 10
        partial_tens, partial_units = left * tens, left * units
        steps.append(f"{left} * {tens} = {partial_tens}")
        steps.append(f"{left} * {units} = {partial_units}")
        steps.append(f"{partial_tens} + {partial_units} = {partial_tens + partial_units}")
        return partial_tens + partial_units
    return left * right


def trace_for_row(row: dict[str, str]) -> str:
    """Return a concise trace only when the supplied id/expression is a train row."""
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("expression"), str):
        raise ValueError("row must contain string id and expression fields")
    known = _canonical_train_rows().get(row["id"])
    if known is None or known["expression"] != row["expression"] or str(row.get("answer")) != known["answer"]:
        raise ValueError("trace generation is restricted to unchanged train.csv rows")
    try:
        tree = ast.parse(row["expression"], mode="eval")
        steps: list[str] = []
        answer, _ = _eval_node(tree.body, steps)
    except (SyntaxError, TypeError) as exc:
        raise ValueError("invalid arithmetic expression") from exc
    if str(answer) != known["answer"]:
        raise ValueError("train answer does not match the expression")
    return "\n".join([*steps, f"FINAL: {answer}"])
