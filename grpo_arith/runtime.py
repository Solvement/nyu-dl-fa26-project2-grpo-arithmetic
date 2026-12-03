"""Record the effective experiment and its end-to-end resource use."""

import hashlib
import json
import time
from pathlib import Path


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class Recorder:
    def __init__(self, cfg):
        import torch

        self.start = time.monotonic()
        self.cfg = cfg
        self.directory = Path(cfg["output_dir"])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        write_json(self.directory / "config.json", cfg)

    def finish(self, history, trainable_parameters, **extra):
        import torch

        assert 0 <= trainable_parameters <= 1_000_000
        canonical = json.dumps(self.cfg, sort_keys=True, separators=(",", ":")).encode()
        stats = {
            **extra,
            "stage": self.cfg["stage"],
            "seed": self.cfg["seed"],
            "config_hash": hashlib.sha256(canonical).hexdigest(),
            "gpu": torch.cuda.get_device_name() if self.cuda else "CPU",
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "seconds": time.monotonic() - self.start,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if self.cuda else 0,
            "trainable_parameters": trainable_parameters,
        }
        write_json(self.directory / "history.json", history)
        write_json(self.directory / "stats.json", stats)
        print(json.dumps(stats, indent=2), flush=True)
