"""Package one scored checkpoint and its predictions for a private OOD download."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def pack(candidate, validation, adapter, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for part, directory in (("validation", validation), ("test", candidate / "test")):
            for name in ("config.json", "stats.json", "history.json", "submission.csv", "traces.jsonl"):
                archive.write(directory / name, f"{part}/{name}")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            archive.write(adapter / name, f"adapter/{name}")
        for name in ("inference_commit.txt", "verified.json"):
            archive.write(candidate / name, name)
    temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "validation", "adapter", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pack(args.candidate, args.validation, args.adapter, args.destination)
