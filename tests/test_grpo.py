import math

import pytest

from grpo_arith.grpo import (
    _accurate_repeat_sampler_class,
    _assert_training_completed,
)


def test_pinned_trl_partial_sampler_length_allows_exact_200_steps():
    import trl
    from trl.trainer.grpo_trainer import RepeatSampler

    assert trl.__version__ == "0.18.1"
    sampler_type = _accurate_repeat_sampler_class(RepeatSampler)
    sampler = sampler_type(
        data_source=list(range(506)),
        mini_repeat_count=8,
        batch_size=32,
        repeat_count=32,
        shuffle=False,
        seed=42,
    )

    # TRL drops the final 26 prompts in each pass but its base __len__ reports all 506.
    assert len(RepeatSampler(list(range(506)), 8, 32, 32, shuffle=False, seed=42)) == 506 * 8 * 32
    assert len(sampler) == 480 * 8 * 32
    assert sum(1 for _ in sampler) == len(sampler)

    reported_batches = len(sampler) // (8 * 32)
    updates_per_epoch = math.ceil(reported_batches / 32)
    assert reported_batches == 480
    assert updates_per_epoch == 15
    assert math.ceil(200 / updates_per_epoch) == 14
    assert 13 * updates_per_epoch == 195


def test_training_completion_guard_rejects_short_run(tmp_path):
    class State:
        global_step = 195

    class Trainer:
        state = State()

    with pytest.raises(RuntimeError, match="stopped at optimizer step 195; expected 200"):
        _assert_training_completed(Trainer(), 200, tmp_path, 50)


def test_training_completion_guard_requires_scheduled_final_checkpoint(tmp_path):
    class State:
        global_step = 200

    class Trainer:
        state = State()

    (tmp_path / "trainer").mkdir()
    with pytest.raises(RuntimeError, match="expected checkpoint is missing"):
        _assert_training_completed(Trainer(), 200, tmp_path, 50)

    (tmp_path / "trainer" / "checkpoint-200").mkdir()
    _assert_training_completed(Trainer(), 200, tmp_path, 50)
