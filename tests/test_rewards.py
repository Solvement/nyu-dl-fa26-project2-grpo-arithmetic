import pytest

from grpo_arith.rewards import make_reward
from reward import INVALID, messages, parse_answer


def test_prompt_has_expression_but_no_answer_leakage():
    row = {"expression": "54 + 5 * 9", "answer": "99"}
    prompt = messages(row["expression"])
    assert len(prompt) == 1
    assert prompt[0]["role"] == "user"
    assert row["expression"] in prompt[0]["content"]
    assert row["answer"] not in prompt[0]["content"]
    assert "FINAL: 42" in prompt[0]["content"]


def test_reward_variants_and_gated_process_credit():
    completions = [
        "14 * 9 = 126\nFINAL: 126",
        "14 * 9 = 125\nFINAL: 126",
        "FINAL: 125",
        "126",
    ]
    answer = [126] * len(completions)
    assert make_reward("exact", process_weight=0)(completions, answer) == [1.0, 1.0, 0.0, 0.0]
    assert make_reward("starter", process_weight=0)(completions, answer) == [1.0, 1.0, 0.1, 0.0]
    assert make_reward("format", process_weight=0)(completions, answer) == [1.0, 1.0, 1.0, 0.0]
    assert make_reward("exact", process_weight=0.2)(completions, answer) == [1.2, 1.0, 0.0, 0.0]
    assert make_reward("process", process_weight=0.2)(completions, answer) == [1.2, 1.0, 0.0, 0.0]
    assert make_reward("starter", process_weight=0.2)(completions, answer) == [1.0, 1.0, 0.1, 0.0]
    assert make_reward("process", process_weight=0.2)(["14 * 9 = 125\nFINAL: 125"], [126]) == [0.0]
    assert make_reward("process", process_weight=0.2)(["1 + 1 = 2\n2 + 2 = 4\n3 + 3 = 6\n4 + 4 = 99\nFINAL: 15"], [15]) == [1.2]


def test_random_reward_is_seeded_and_trl_message_completions_supported():
    reward_a = make_reward("random", seed=5)
    reward_b = make_reward("random", seed=5)
    inputs = [[{"role": "assistant", "content": "FINAL: 2"}] for _ in range(3)]
    assert reward_a(inputs, [2] * 3) == reward_b(inputs, [2] * 3)
    assert len(reward_a(inputs, [2] * 3)) == 3
    assert set(reward_a(inputs, [2] * 3)) <= {0.0, 1.0}


def test_reward_validation_and_shared_parser():
    with pytest.raises(ValueError):
        make_reward("unknown")
    with pytest.raises(ValueError):
        make_reward("process", process_weight=0.21)
    assert parse_answer("FINAL: 7") == 7
    assert parse_answer("7") == INVALID


@pytest.mark.parametrize("text, expected", [
    ("work\nFINAL: -12", -12),
    ("final: +0012\n", 12),
    ("FINAL: 42\nFINAL: 42", INVALID),
    ("FINAL: 42\nthen more", INVALID),
    ("FINAL: 42.0", INVALID),
    ("FINAL: 1234567", INVALID),
    ("", INVALID),
])
def test_fixed_final_line_protocol(text, expected):
    assert parse_answer(text) == expected
