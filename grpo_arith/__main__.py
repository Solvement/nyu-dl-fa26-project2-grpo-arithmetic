"""Run one experiment from its resolved JSON configuration."""

import argparse
import importlib
import json
from pathlib import Path

from .runtime import Recorder


def load_config(path, parents=()):
    path = Path(path).resolve()
    if path in parents:
        raise ValueError(f"Circular config inheritance in {path.name}")
    config = json.loads(path.read_text(encoding="utf-8"))
    parent = config.pop("extends", None)
    if parent:
        config = {**load_config(path.parent / parent, (*parents, path)), **config}
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    for name in ("output-dir", "adapter", "profile-path", "data", "backend"):
        parser.add_argument("--" + name)
    for name in ("steps", "limit", "batch-size", "k"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--use-vllm", action=argparse.BooleanOptionalAction)
    args = vars(parser.parse_args())
    path = args.pop("config")
    cfg = load_config(path)
    cfg.setdefault("output_dir", f"runs/{path.stem}")
    cfg.update({name: value for name, value in args.items() if value is not None})
    stage = cfg["stage"]
    if stage not in {"predict", "profile", "sft", "grpo"}:
        parser.error(f"Unknown stage {stage}")
    if stage != "predict" and cfg.get("data") is not None:
        parser.error("Only prediction accepts a data file. Training and profiling load train.csv.")
    if not 1 <= cfg.get("max_completion_length", 128) <= 128:
        parser.error("max_completion_length must be between 1 and 128")
    from transformers import set_seed

    set_seed(cfg["seed"])
    recorder = Recorder(cfg)
    importlib.import_module(f"grpo_arith.{stage}").run(cfg, recorder)


if __name__ == "__main__":
    main()
