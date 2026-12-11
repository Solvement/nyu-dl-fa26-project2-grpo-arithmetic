"""Elementwise-average two compatible LoRA adapter state dictionaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file, save_file


def average(left: Path, right: Path, destination: Path) -> None:
    left_cfg = json.loads((left / "adapter_config.json").read_text(encoding="utf-8"))
    right_cfg = json.loads((right / "adapter_config.json").read_text(encoding="utf-8"))
    comparable_left = {**left_cfg, "target_modules": sorted(left_cfg.get("target_modules", []))}
    comparable_right = {**right_cfg, "target_modules": sorted(right_cfg.get("target_modules", []))}
    if comparable_left != comparable_right:
        raise ValueError("Adapter configurations do not match exactly")
    a = load_file(str(left / "adapter_model.safetensors"))
    b = load_file(str(right / "adapter_model.safetensors"))
    if a.keys() != b.keys() or any(a[k].shape != b[k].shape for k in a):
        raise ValueError("Adapter state dictionaries do not have identical keys and shapes")
    averaged = {k: ((a[k].float() + b[k].float()) * 0.5).to(a[k].dtype).contiguous() for k in a}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "adapter_config.json").write_text(json.dumps(left_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(averaged, str(destination / "adapter_model.safetensors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    average(args.left, args.right, args.destination)
    print(f"Wrote adapter average to {args.destination}")


if __name__ == "__main__":
    main()
