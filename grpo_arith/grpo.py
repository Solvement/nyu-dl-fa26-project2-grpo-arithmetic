"""Pinned TRL 0.18.1 GRPO training stage."""
from __future__ import annotations

from pathlib import Path

from .model import _normalize_spec, assert_own_sft_adapter, check_trainable_lora, load_base, make_lora


def validate_grpo_batch(batch_size: int, grad_accum: int, num_generations: int) -> int:
    """Validate the pinned TRL generation batch and return its effective size."""
    effective = int(batch_size) * int(grad_accum)
    generations = int(num_generations)
    if batch_size < 1 or grad_accum < 1 or generations < 2 or effective % generations:
        raise ValueError(
            "per_device_train_batch_size * gradient_accumulation_steps must be divisible "
            "by num_generations (which must be at least two)."
        )
    return effective


def _accurate_repeat_sampler_class(base_sampler):
    """Match RepeatSampler.__len__ to its iterator, which drops partial groups."""

    class AccurateRepeatSampler(base_sampler):
        def __len__(self):
            complete_samples = (self.num_samples // self.batch_size) * self.batch_size
            return complete_samples * self.mini_repeat_count * self.repeat_count

    return AccurateRepeatSampler


def _assert_training_completed(trainer, steps: int, output: Path, save_steps: int) -> None:
    actual_steps = int(trainer.state.global_step)
    if steps > 0 and actual_steps != steps:
        raise RuntimeError(f"GRPO stopped at optimizer step {actual_steps}; expected {steps}.")
    if steps > 0 and save_steps > 0 and steps % save_steps == 0:
        checkpoint = output / "trainer" / f"checkpoint-{steps}"
        if not checkpoint.is_dir():
            raise RuntimeError(f"GRPO reached step {steps}, but expected checkpoint is missing: {checkpoint}")


def run(cfg: dict, recorder):
    """Run GRPO from base or resume only a compatible SFT adapter."""
    from datasets import Dataset
    from peft import PeftModel
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from trl.trainer.grpo_trainer import RepeatSampler
    from grpo_arith.data import training_rows
    from grpo_arith.rewards import make_reward, messages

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
    ds = Dataset.from_list([{"prompt": messages(row["expression"]), "answer": int(row["answer"])} for row in rows])
    reward_fn = make_reward(cfg.get("reward", "exact"), seed=seed, process_weight=float(cfg.get("process_weight", 0.0)))
    generations = int(cfg.get("num_generations", 8))
    batch = int(cfg.get("batch_size", generations))
    accum = int(cfg.get("grad_accum", 1))
    validate_grpo_batch(batch, accum, generations)
    use_vllm = bool(cfg.get("use_vllm", False))
    args = GRPOConfig(
        output_dir=str(output / "trainer"), max_steps=int(cfg.get("steps", -1) or -1),
        num_train_epochs=float(cfg.get("epochs", 1)),
        per_device_train_batch_size=batch, gradient_accumulation_steps=accum,
        num_generations=generations, max_prompt_length=128,
        max_completion_length=int(cfg.get("max_completion_length", 128)),
        learning_rate=float(cfg.get("lr", 1e-5)), warmup_steps=int(cfg.get("warmup_steps", 0)),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "constant"),
        temperature=float(cfg.get("temperature", 1.0)), top_p=1.0, top_k=None,
        beta=float(cfg.get("beta", 0.0)), loss_type=cfg.get("loss_type", "dr_grpo"),
        scale_rewards=cfg.get("scale_rewards", False),
        fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=float(cfg.get("vllm_gpu_memory_utilization", 0.35)),
        logging_steps=int(cfg.get("logging_steps", 5)),
        save_strategy="steps" if cfg.get("save_steps") else "no",
        save_steps=int(cfg.get("save_steps", 500) or 500),
        report_to="none", remove_unused_columns=False, seed=seed,
    )
    accurate_sampler = _accurate_repeat_sampler_class(RepeatSampler)

    class StepAccurateGRPOTrainer(GRPOTrainer):
        def _get_train_sampler(self, dataset=None):
            if dataset is None:
                dataset = self.train_dataset
            return accurate_sampler(
                data_source=dataset,
                mini_repeat_count=self.num_generations,
                batch_size=self.args.generation_batch_size // self.num_generations,
                repeat_count=self.num_iterations * self.args.steps_per_generation,
                shuffle=self.shuffle_dataset,
                seed=self.args.seed,
            )

    trainer = StepAccurateGRPOTrainer(model=model, args=args, processing_class=tokenizer,
                                     reward_funcs=reward_fn, train_dataset=ds)
    trainer.train()
    _assert_training_completed(trainer, int(cfg.get("steps", -1) or -1), output,
                               int(cfg.get("save_steps", 0) or 0))
    adapter_dir = output / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    history = list(trainer.state.log_history)
    recorder.finish(history, trainable, adapter=str(adapter_dir), examples=len(rows))
    return history
