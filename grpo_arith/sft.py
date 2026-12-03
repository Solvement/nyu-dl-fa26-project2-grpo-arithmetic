"""Completion-only LoRA SFT warm start."""
from __future__ import annotations

import json
from pathlib import Path

from .model import BASE_MODEL, _normalize_spec, assert_own_sft_adapter, check_trainable_lora, load_base, make_lora


def run(cfg: dict, recorder):
    """Train on the completion portion of deterministic traces and record metrics."""
    from datasets import Dataset
    from peft import PeftModel
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer
    from grpo_arith.data import training_rows
    from grpo_arith.rewards import messages
    from grpo_arith.traces import trace_for_row

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    model, tokenizer, bf16 = load_base()
    lora = _normalize_spec(cfg.get("lora"))
    if cfg.get("adapter"):
        adapter = assert_own_sft_adapter(cfg["adapter"], lora)
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
        trainable = check_trainable_lora(model)
    else:
        model = make_lora(model, lora)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rows = training_rows(profile_path=cfg.get("profile_path"), seed=seed)
    examples = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(messages(row["expression"]), tokenize=False, add_generation_prompt=True)
        examples.append({"prompt": prompt, "completion": trace_for_row(row) + tokenizer.eos_token})
    if not examples:
        raise ValueError("SFT dataset is empty.")
    dataset = Dataset.from_list(examples)
    args = SFTConfig(
        output_dir=str(output / "trainer"), num_train_epochs=float(cfg.get("epochs", 1)),
        max_steps=int(cfg.get("steps", -1) or -1),
        per_device_train_batch_size=int(cfg.get("batch_size", 8)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 1)),
        learning_rate=float(cfg.get("lr", 1e-4)), warmup_steps=int(cfg.get("warmup_steps", 0)),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        logging_steps=int(cfg.get("logging_steps", 5)), save_strategy="no", report_to="none",
        completion_only_loss=True, packing=False, max_length=int(cfg.get("max_completion_length", 128)) + 192,
        fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, seed=seed,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer)
    # Includes the supervised EOS token after the trace.
    if any(not 1 < sum(mask) <= 81 for mask in trainer.train_dataset["completion_mask"]):
        raise ValueError("Expected a nonempty training trace of at most 80 Qwen tokens plus EOS")
    trainer.train()
    adapter_dir = output / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    (adapter_dir / "grpo_arith_sft.json").write_text(json.dumps({
        "stage": "sft", "base_model": BASE_MODEL, "lora": lora, "seed": seed,
    }, indent=2), encoding="utf-8")
    history = list(trainer.state.log_history)
    recorder.finish(history, trainable, examples=len(examples), adapter=str(adapter_dir))
    return history
