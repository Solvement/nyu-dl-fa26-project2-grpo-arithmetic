"""Base-model loading and budget-checked LoRA construction."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TRAINABLE_PARAMETER_CAP = 1_000_000
DEFAULT_LORA = {
    "r": 2,
    "alpha": 32,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "rank_pattern": {"q_proj": 1, "k_proj": 1, "v_proj": 1, "o_proj": 1},
}


def load_tokenizer():
    """Load the pinned project tokenizer without requiring a CUDA device."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base(device: str | None = None):
    """Load the base causal LM and tokenizer; return (model, tokenizer, bf16)."""
    import torch
    from transformers import AutoModelForCausalLM

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    bf16 = bool(device == "cuda" and torch.cuda.get_device_capability()[0] >= 8)
    dtype = torch.bfloat16 if bf16 else (torch.float16 if device == "cuda" else torch.float32)
    tokenizer = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=dtype, attn_implementation="sdpa"
    ).to(device)
    return model, tokenizer, bf16


def _normalize_spec(spec: Mapping[str, Any] | None) -> dict[str, Any]:
    spec = dict(DEFAULT_LORA if spec is None else spec)
    targets = spec.get("target_modules", DEFAULT_LORA["target_modules"])
    if isinstance(targets, str):
        targets = [targets]
    return {
        "r": int(spec.get("r", DEFAULT_LORA["r"])),
        "alpha": int(spec.get("alpha", DEFAULT_LORA["alpha"])),
        "target_modules": list(targets),
        "rank_pattern": {str(key): int(rank) for key, rank in spec.get("rank_pattern", {}).items()},
    }


def make_lora(model, spec: Mapping[str, Any] | None = None):
    """Attach the configured LoRA modules, print and enforce the 1M trainable cap."""
    from peft import LoraConfig, get_peft_model

    cfg = _normalize_spec(spec)
    available = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    missing = sorted(set(cfg["target_modules"]) - available)
    if missing:
        raise ValueError(f"LoRA target modules were not found in the model: {missing}")
    invalid_patterns = sorted(set(cfg["rank_pattern"]) - set(cfg["target_modules"]))
    if invalid_patterns:
        raise ValueError(f"rank_pattern keys must name target modules: {invalid_patterns}")
    if cfg["r"] < 1 or cfg["alpha"] < 1 or any(int(rank) < 1 for rank in cfg["rank_pattern"].values()):
        raise ValueError("LoRA ranks and alpha must be positive integers.")
    peft_cfg = LoraConfig(
        task_type="CAUSAL_LM", r=cfg["r"], lora_alpha=cfg["alpha"],
        target_modules=cfg["target_modules"], rank_pattern=cfg["rank_pattern"],
        lora_dropout=0.0, bias="none",
    )
    adapted = get_peft_model(model, peft_cfg)
    check_trainable_lora(adapted)
    return adapted


def check_trainable_lora(model):
    import torch

    count = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if ".lora_A." not in name and ".lora_B." not in name:
            raise ValueError(f"Unexpected trainable base or non-LoRA parameter {name}")
        if parameter.dtype != torch.float32:
            parameter.data = parameter.data.float()
        count += parameter.numel()
    print(f"Trainable parameters: {count:,}")
    if count <= 0 or count > TRAINABLE_PARAMETER_CAP:
        raise ValueError(f"Trainable parameter count {count:,} is outside (0, {TRAINABLE_PARAMETER_CAP:,}].")
    return count


def count_lora_parameters(model_config, spec: Mapping[str, Any] | None = None) -> int:
    """Count Qwen2.5-0.5B linear LoRA parameters from a config, on CPU/meta."""
    cfg = _normalize_spec(spec)
    hidden = int(model_config.hidden_size)
    intermediate = int(model_config.intermediate_size)
    heads = int(model_config.num_attention_heads)
    kv_heads = int(getattr(model_config, "num_key_value_heads", heads))
    head_dim = int(getattr(model_config, "head_dim", hidden // heads))
    layers = int(model_config.num_hidden_layers)
    widths = {
        "q_proj": (hidden, heads * head_dim),
        "k_proj": (hidden, kv_heads * head_dim),
        "v_proj": (hidden, kv_heads * head_dim),
        "o_proj": (heads * head_dim, hidden),
        "gate_proj": (hidden, intermediate),
        "up_proj": (hidden, intermediate),
        "down_proj": (intermediate, hidden),
    }
    unknown = sorted(set(cfg["target_modules"]) - set(widths))
    if unknown:
        raise ValueError(f"Unsupported modules for Qwen parameter counting: {unknown}")
    return layers * sum(
        (widths[name][0] + widths[name][1]) * int(cfg["rank_pattern"].get(name, cfg["r"]))
        for name in cfg["target_modules"]
    )


def assert_own_sft_adapter(adapter: str | Path, lora_spec: Mapping[str, Any] | None = None) -> Path:
    """Require an adapter saved by this package's SFT stage with matching LoRA spec."""
    import json

    path = Path(adapter)
    marker = path / "grpo_arith_sft.json"
    if not path.is_dir():
        raise ValueError("GRPO may resume only from an adapter produced by grpo_arith.sft.")
    if not marker.is_file():
        # P0 SFT adapters predate the in-adapter provenance marker. Accept them
        # only when their sibling run record and PEFT config identify the same
        # project SFT stage, base model, and LoRA specification.
        run_config = path.parent / "config.json"
        peft_config = path / "adapter_config.json"
        if not run_config.is_file() or not peft_config.is_file():
            raise ValueError("GRPO may resume only from an adapter produced by grpo_arith.sft.")
        recorded = json.loads(run_config.read_text(encoding="utf-8"))
        peft = json.loads(peft_config.read_text(encoding="utf-8"))
        spec = _normalize_spec(lora_spec)
        peft_rank_pattern = {str(key): int(value) for key, value in peft.get("rank_pattern", {}).items()}
        if (recorded.get("stage") != "sft" or recorded.get("lora") != spec
                or peft.get("peft_type") != "LORA" or peft.get("task_type") != "CAUSAL_LM"
                or peft.get("base_model_name_or_path") != BASE_MODEL
                or int(peft.get("r", -1)) != spec["r"]
                or int(peft.get("lora_alpha", -1)) != spec["alpha"]
                or set(peft.get("target_modules", [])) != set(spec["target_modules"])
                or peft_rank_pattern != spec["rank_pattern"]):
            raise ValueError("The supplied legacy adapter is not a compatible project SFT checkpoint.")
        return path
    metadata = json.loads(marker.read_text(encoding="utf-8"))
    if metadata.get("stage") != "sft" or metadata.get("base_model") != BASE_MODEL:
        raise ValueError("The supplied adapter is not a compatible project SFT checkpoint.")
    if metadata.get("lora") != _normalize_spec(lora_spec):
        raise ValueError("The SFT adapter LoRA settings do not match cfg['lora'].")
    return path
