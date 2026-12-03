"""Deterministic, lightweight TRL-compatible rewards."""

from __future__ import annotations

import operator
import random
import re
from collections.abc import Callable

from reward import INVALID, messages, parse_answer


_EQUATION = re.compile(r"(?m)^[ \t]*(-?\d+)[ \t]*([+*\-])[ \t]*(-?\d+)[ \t]*=[ \t]*(-?\d+)[ \t]*$")
_OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return str(completion[0].get("content", ""))
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def _gold(answer) -> int:
    if isinstance(answer, (list, tuple)) and len(answer) == 1:
        answer = answer[0]
    return int(answer)


def _process_fraction(text: str) -> float:
    equations = _EQUATION.findall(text)[:3]
    if not equations:
        return 0.0
    correct = 0
    for left, op, right, result in equations:
        fn = _OPERATIONS[op]
        correct += int(fn(int(left), int(right)) == int(result))
    return correct / len(equations)


def make_reward(name: str, seed: int = 42, process_weight: float = 0.0) -> Callable:
    """Build an exact, starter, format, random, or gated-process TRL reward."""
    supported = {"exact", "starter", "format", "random", "process"}
    if name not in supported:
        raise ValueError(f"unknown reward {name!r}; expected one of {sorted(supported)}")
    if not 0 <= process_weight <= 0.2:
        raise ValueError("process_weight must be between 0 and 0.2")
    rng = random.Random(seed)

    def reward(completions, answer, **kwargs):
        texts = [_text(c) for c in completions]
        answers = answer if isinstance(answer, (list, tuple)) else [answer] * len(texts)
        if len(answers) != len(texts):
            raise ValueError("completion and answer batch sizes differ")
        golds = [_gold(a) for a in answers]
        if name == "random":
            return [float(rng.random() < 0.5) for _ in texts]
        parsed = [parse_answer(t) for t in texts]
        exact = [int(p == a) for p, a in zip(parsed, golds)]
        if name == "exact" or name == "process":
            base = [float(ok) for ok in exact]
        elif name == "format":
            base = [float(p != INVALID) for p in parsed]
        else:  # starter
            base = [1.0 if ok else 0.1 if p != INVALID else 0.0 for ok, p in zip(exact, parsed)]
        active_process_weight = process_weight if name == "process" or (name == "exact" and process_weight > 0) else 0.0
        if not active_process_weight:
            return base
        return [score + active_process_weight * _process_fraction(t) if ok else score
                for score, ok, t in zip(base, exact, texts)]

    reward.__name__ = f"{name}_reward"
    return reward


__all__ = ["make_reward", "messages", "parse_answer"]
