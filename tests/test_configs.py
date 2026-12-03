"""Check the shipped comparisons and their actual PEFT budgets on CPU."""

from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpo_arith.__main__ import load_config
from grpo_arith.model import make_lora


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name, expected", [("e0_starter", 540_672), ("e2_sft", 964_608)])
def test_actual_shipped_parameter_counts(name, expected):
    cfg = load_config(CONFIGS / f"{name}.json")
    qwen = Qwen2Config(hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                      num_attention_heads=14, num_key_value_heads=2, vocab_size=151936)
    with torch.device("meta"):
        adapted = make_lora(Qwen2ForCausalLM(qwen), cfg["lora"])
    assert sum(p.numel() for p in adapted.parameters() if p.requires_grad) == expected
    assert all(not p.requires_grad or "lora_" in n for n, p in adapted.named_parameters())


@pytest.mark.parametrize("name, reward", [("e4a_format", "format"), ("e4b_random", "random")])
def test_controls_isolate_reward(name, reward):
    main = load_config(CONFIGS / "e3_grpo.json")
    assert load_config(CONFIGS / f"{name}.json") == {**main, "reward": reward}


def test_every_stage_uses_fixed_budget_and_only_prediction_accepts_data():
    for path in CONFIGS.glob("*.json"):
        cfg = load_config(path)
        assert 1 <= cfg["max_completion_length"] <= 128
        if cfg["stage"] != "predict":
            assert "data" not in cfg
