"""Shared, frozen inference loading and generation helpers."""
from __future__ import annotations

import json
import platform
import tempfile
from pathlib import Path
from typing import Any

from reward import messages

MAX_COMPLETION_LENGTH = 128
ADAPTER_PARAMETER_CAP = 1_000_000
# EOS IDs from the fixed Instruct checkpoint's generation_config.json.
QWEN_EOS_IDS = [151645, 151643]
GREEDY_REPETITION_PENALTY = 1.0


def validate_max_tokens(value: Any) -> int:
    value = int(value)
    if not 1 <= value <= MAX_COMPLETION_LENGTH:
        raise ValueError(f"max_completion_length must be between 1 and {MAX_COMPLETION_LENGTH}")
    return value


def format_prompts(tokenizer: Any, rows: list[dict[str, Any]]) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            messages(row["expression"]), tokenize=False, add_generation_prompt=True
        )
        for row in rows
    ]


def validate_local_adapter(adapter: str | Path) -> Path:
    """Validate a local PEFT LoRA checkpoint against this project's base model."""
    from .model import BASE_MODEL

    path = Path(adapter).expanduser()
    if not path.is_dir():
        raise ValueError("adapter must be a local directory")
    config_path = path / "adapter_config.json"
    try:
        adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"adapter_config.json is missing or invalid: {exc}") from exc
    if str(adapter_config.get("peft_type", "")).upper() != "LORA":
        raise ValueError("adapter must use PEFT LoRA")
    if str(adapter_config.get("task_type", "")).upper() != "CAUSAL_LM":
        raise ValueError("adapter must have task_type CAUSAL_LM")
    base = adapter_config.get("base_model_name_or_path")
    if base != BASE_MODEL:
        raise ValueError(f"adapter base model must be {BASE_MODEL}")
    if adapter_config.get("modules_to_save") or adapter_config.get("bias", "none") != "none":
        raise ValueError("Expected a LoRA-only adapter with a frozen base and bias")
    if not any((path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        raise ValueError("adapter weights are missing")
    return path


def _count_lora(model) -> int:
    return sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    )


def validate_adapter_parameter_count(count: int) -> int:
    count = int(count)
    print(f"Adapter parameters: {count:,}", flush=True)
    if not 0 <= count <= ADAPTER_PARAMETER_CAP:
        raise ValueError(
            f"adapter parameter count {count:,} exceeds the "
            f"{ADAPTER_PARAMETER_CAP:,} inference cap"
        )
    return count


def _freeze_and_count(model) -> int:
    model.requires_grad_(False)
    active = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if active:
        raise RuntimeError(f"inference model has active gradients: {active[:5]}")
    return sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)


def load_inference(cfg: dict[str, Any]):
    """Return (engine, tokenizer, metadata) for HF or optional Linux vLLM."""
    from .model import BASE_MODEL, load_base

    backend = cfg.get("backend", "hf")
    if backend not in {"hf", "vllm"}:
        raise ValueError("backend must be 'hf' or 'vllm'")
    adapter_path = None
    if cfg.get("adapter"):
        adapter_path = validate_local_adapter(cfg["adapter"])

    if backend == "vllm" and platform.system() != "Linux":
        raise RuntimeError("vLLM inference is supported only on Linux")

    import torch
    from peft import PeftModel

    if backend == "vllm" and adapter_path is None:
        # Count the actual configured HF model on meta without holding a second
        # copy of the weights alongside vLLM's own model allocation.
        from transformers import AutoConfig, AutoModelForCausalLM
        from .model import load_tokenizer

        config = AutoConfig.from_pretrained(BASE_MODEL)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
        tokenizer = load_tokenizer()
        frozen_parameters = _freeze_and_count(model)
        del model
        model = None
        adapter_parameters = validate_adapter_parameter_count(0)
    else:
        model, tokenizer, _ = load_base()
        if adapter_path:
            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
        adapter_parameters = validate_adapter_parameter_count(
            _count_lora(model) if adapter_path else 0
        )
        frozen_parameters = _freeze_and_count(model)
        model.eval()
        model.config.use_cache = True

    if backend == "hf":
        return model, tokenizer, {
            "adapter_parameters": adapter_parameters,
            "frozen_parameters": frozen_parameters,
            "backend": backend,
            "temporary_model_dir": None,
        }

    # vLLM does not consistently support nonuniform LoRA rank patterns. Merge
    # the validated adapter into a temporary full model before constructing it.
    temporary = tempfile.TemporaryDirectory(prefix="grpo-arith-vllm-") if adapter_path else None
    vllm_model_path = BASE_MODEL
    if adapter_path:
        merged = model.merge_and_unload(safe_merge=True)
        frozen_parameters = _freeze_and_count(merged)
        merged.save_pretrained(temporary.name, safe_serialization=True)
        tokenizer.save_pretrained(temporary.name)
        vllm_model_path = temporary.name
        del merged, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        from vllm import LLM
    except ImportError as exc:
        if temporary is not None:
            temporary.cleanup()
        raise RuntimeError("backend='vllm' requires vLLM installed on Linux") from exc
    engine = LLM(model=vllm_model_path, tokenizer=vllm_model_path if adapter_path else BASE_MODEL)
    metadata = {
        "adapter_parameters": adapter_parameters,
        "frozen_parameters": frozen_parameters,
        "backend": backend,
        "temporary_model_dir": temporary,
    }
    return engine, tokenizer, metadata


def generate_completions(
    engine: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    backend: str,
    max_tokens: int,
    sampled: bool = False,
    finish_reasons: list[str] | None = None,
) -> list[str]:
    """Generate one completion per prompt with the stage's fixed protocol."""
    max_tokens = validate_max_tokens(max_tokens)
    if backend == "vllm":
        if sampled:
            raise ValueError("vLLM backend is only enabled for greedy prediction")
        from vllm import SamplingParams

        outputs = engine.generate(
            prompts,
            SamplingParams(temperature=0.0, max_tokens=max_tokens, n=1,
                           repetition_penalty=GREEDY_REPETITION_PENALTY, stop_token_ids=QWEN_EOS_IDS),
            use_tqdm=False,
        )
        if finish_reasons is not None:
            finish_reasons.extend(item.outputs[0].finish_reason for item in outputs)
        return [item.outputs[0].text for item in outputs]
    if backend != "hf":
        raise ValueError("backend must be 'hf' or 'vllm'")

    import torch

    inputs = tokenizer(
        prompts, padding=True, add_special_tokens=False, return_tensors="pt"
    )
    if hasattr(inputs, "to"):
        device = next(engine.parameters()).device
        inputs = inputs.to(device)
    generate_args = {
        "max_new_tokens": max_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "num_beams": 1,
        "num_return_sequences": 1,
        "eos_token_id": QWEN_EOS_IDS,
        "use_cache": True,
    }
    if sampled:
        generate_args.update(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
    else:
        generate_args.update(do_sample=False, repetition_penalty=GREEDY_REPETITION_PENALTY)
    with torch.inference_mode():
        generated = engine.generate(**inputs, **generate_args)
    width = inputs["input_ids"].shape[1]
    completions = generated[:, width:]
    if finish_reasons is not None:
        for ids in completions.tolist():
            finish_reasons.append("length" if len(ids) == max_tokens and not any(token in QWEN_EOS_IDS for token in ids) else "stop")
    return tokenizer.batch_decode(completions, skip_special_tokens=True)


def cleanup_inference(metadata: dict[str, Any]) -> None:
    temporary = metadata.get("temporary_model_dir")
    if temporary is not None:
        temporary.cleanup()
