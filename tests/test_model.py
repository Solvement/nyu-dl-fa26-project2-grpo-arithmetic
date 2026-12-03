"""CPU/meta-device LoRA shape and trainable-count regression tests."""
import torch
import json
import pytest
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpo_arith.grpo import validate_grpo_batch
from grpo_arith.model import (
    BASE_MODEL,
    DEFAULT_LORA,
    TRAINABLE_PARAMETER_CAP,
    assert_own_sft_adapter,
    count_lora_parameters,
    make_lora,
)


def _qwen_config():
    return Qwen2Config(
        vocab_size=151936,
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
    )


def test_default_lora_count_matches_meta_peft_model(capsys):
    """Use a real Qwen module tree on meta so no model weights/GPU are allocated."""
    config = _qwen_config()
    with torch.device("meta"):
        model = Qwen2ForCausalLM(config)
        adapted = make_lora(model, DEFAULT_LORA)
    actual = sum(p.numel() for p in adapted.parameters() if p.requires_grad)
    assert actual == 964_608
    assert actual == count_lora_parameters(config, DEFAULT_LORA)
    assert actual <= TRAINABLE_PARAMETER_CAP
    assert "Trainable parameters: 964,608" in capsys.readouterr().out


def test_wider_lora_is_rejected_after_actual_count():
    """The cap is checked against PEFT's actual trainable parameter tensors."""
    config = _qwen_config()
    wide = {
        "r": 2,
        "alpha": 32,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "rank_pattern": {},
    }
    with torch.device("meta"):
        model = Qwen2ForCausalLM(config)
        with pytest.raises(ValueError, match="outside"):
            make_lora(model, wide)


@pytest.mark.parametrize(
    ("batch", "accum", "generations", "expected"),
    [(2, 4, 4, 8), (8, 32, 8, 256), (2, 1, 2, 2)],
)
def test_grpo_effective_generation_batch(batch, accum, generations, expected):
    assert validate_grpo_batch(batch, accum, generations) == expected


def test_grpo_batch_rejects_nondivisible_generation_batch():
    with pytest.raises(ValueError, match="must be divisible"):
        validate_grpo_batch(2, 1, 4)


def test_resume_requires_our_sft_metadata(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "grpo_arith_sft.json").write_text(json.dumps({
        "stage": "sft", "base_model": BASE_MODEL, "lora": DEFAULT_LORA,
    }), encoding="utf-8")
    assert_own_sft_adapter(adapter, DEFAULT_LORA)
    (adapter / "grpo_arith_sft.json").write_text(json.dumps({
        "stage": "grpo", "base_model": BASE_MODEL, "lora": DEFAULT_LORA,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="SFT checkpoint"):
        assert_own_sft_adapter(adapter, DEFAULT_LORA)


def test_sft_trainer_masks_prompt_tokens(tmp_path):
    """Exercise TRL's real preprocessing and collator for completion-only labels."""
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from trl import SFTConfig, SFTTrainer

    raw_tokenizer = Tokenizer(WordLevel(
        {"[PAD]": 0, "[UNK]": 1, "question": 2, "answer": 3}, unk_token="[UNK]"
    ))
    raw_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer, pad_token="[PAD]", eos_token="[PAD]", unk_token="[UNK]"
    )
    config = GPT2Config(
        vocab_size=4, n_positions=16, n_ctx=16, n_embd=16, n_layer=1, n_head=2,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = GPT2LMHeadModel(config)
    dataset = Dataset.from_list([{"prompt": "question ", "completion": "answer"}])
    args = SFTConfig(
        output_dir=str(tmp_path), per_device_train_batch_size=1, use_cpu=True, bf16=False,
        max_length=8, completion_only_loss=True, packing=False, report_to="none",
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer)
    sample = trainer.train_dataset[0]
    batch = trainer.data_collator([sample])
    input_ids = batch["input_ids"][0]
    labels = batch["labels"][0]
    prompt_id = tokenizer.convert_tokens_to_ids("question")
    completion_id = tokenizer.convert_tokens_to_ids("answer")
    prompt_index = (input_ids == prompt_id).nonzero().item()
    completion_index = (input_ids == completion_id).nonzero().item()
    assert labels[prompt_index].item() == -100
    assert labels[completion_index].item() == completion_id


def test_own_sft_adapter_loads_trainable_on_fresh_base(tmp_path):
    from peft import PeftModel

    config = Qwen2Config(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2,
    )
    spec = {"r": 1, "alpha": 8, "target_modules": ["q_proj", "v_proj"], "rank_pattern": {}}
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    trained = make_lora(Qwen2ForCausalLM(config), spec)
    trained.save_pretrained(adapter_dir, save_embedding_layers=False)
    (adapter_dir / "grpo_arith_sft.json").write_text(json.dumps({
        "stage": "sft", "base_model": BASE_MODEL,
        "lora": {**spec, "target_modules": list(spec["target_modules"]), "rank_pattern": {}},
    }), encoding="utf-8")

    checkpoint = assert_own_sft_adapter(adapter_dir, spec)
    resumed = PeftModel.from_pretrained(Qwen2ForCausalLM(config), str(checkpoint), is_trainable=True)
    assert sum(p.numel() for p in resumed.parameters() if p.requires_grad) > 0
