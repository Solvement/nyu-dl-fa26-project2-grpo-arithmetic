"""Plot recorded GRPO metrics and compare validation runs on the same questions."""

import argparse
import csv
import json
from pathlib import Path


def figures(run_root, output_dir):
    import matplotlib.pyplot as plt

    root, out = Path(run_root), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted(root.rglob("stats.json"))
    metrics = [
        ("reward", "Mean sampled reward"),
        ("frac_reward_zero_std", "Groups with zero reward variance"),
        ("completions/mean_length", "Mean completion length (tokens)"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), constrained_layout=True)
    comparisons = []
    for stats_path in runs:
        directory = stats_path.parent
        name = directory.relative_to(root).as_posix()
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        if stats.get("stage") == "grpo":
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            for ax, (key, _) in zip(axes, metrics):
                points = [(r["step"], r[key]) for r in history if key in r and "step" in r]
                if points:
                    ax.plot(*zip(*points), marker=".", label=name)
        acc = stats.get("accuracy")
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if acc and Path(config.get("data", "")).name == "validation.csv":
            with (directory / "submission.csv").open(encoding="utf-8", newline="") as stream:
                ids = tuple(row["id"] for row in csv.DictReader(stream))
            comparisons.append((ids, {"run": name, "n": len(ids), **acc}))
    for ax, (_, title) in zip(axes, metrics):
        ax.set(xlabel="Optimizer step", ylabel=title)
        if ax.lines:
            ax.legend()
    fig.savefig(out / "training.png", dpi=160)
    plt.close(fig)
    columns = ["run", "n", "all", "easy", "medium", "hard"]
    with (out / "validation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row for _, row in comparisons)
    # Different limits describe different cohorts and get separate panels.
    groups = {}
    for ids, row in comparisons:
        groups.setdefault(ids, []).append(row)
    if groups:
        fig, axes = plt.subplots(len(groups), 1, squeeze=False, figsize=(9, 3.5 * len(groups)), constrained_layout=True)
        for ax, (ids, rows) in zip(axes.flat, groups.items()):
            for index, label in enumerate(columns[2:]):
                positions = [i + (index - 1.5) * 0.19 for i in range(len(rows))]
                scores = [r[label] if r.get(label) is not None else float("nan") for r in rows]
                ax.bar(positions, scores, width=0.18, label=label)
            ax.set_xticks(range(len(rows)), [r["run"] for r in rows])
            ax.set(ylabel="Exact-match accuracy", title=f"Validation · {len(ids)} rows", ylim=(0, 1))
            ax.tick_params(axis="x", rotation=20)
            ax.legend()
        fig.savefig(out / "validation.png", dpi=160)
        plt.close(fig)
    return [row for _, row in comparisons]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output-dir", default="runs/figures")
    args = parser.parse_args()
    for row in figures(args.runs, args.output_dir):
        print(row)
