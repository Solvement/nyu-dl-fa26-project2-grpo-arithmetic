"""Render the P0 and seed-43 training metrics from training_curves.csv."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "training_curves.csv"
OUTPUT = ROOT / "training_curves.png"
METRICS = (
    ("mean_reward", "Mean reward", (0.35, 1.02)),
    ("zero_variance_fraction", "Zero-variance groups", (-0.04, 1.04)),
    ("mean_completion_tokens", "Mean completion tokens", None),
    ("loss", "Loss", None),
)
RUNS = {
    "seed42_exact": ("Exact reward · seed 42", "#1f77b4", "-"),
    "seed42_format": ("Format only · seed 42", "#ff7f0e", "-"),
    "seed42_random": ("Random reward · seed 42", "#2ca02c", "-"),
    "seed43_exact": ("Exact reward · seed 43", "#1f77b4", "--"),
    "seed43_format": ("Format only · seed 43", "#ff7f0e", "--"),
}


def main() -> None:
    series: dict[str, list[dict[str, float]]] = {name: [] for name in RUNS}
    with INPUT.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["run"] not in series:
                continue
            series[row["run"]].append({
                "step": float(row["step"]),
                **{key: float(row[key]) for key, _, _ in METRICS if row[key]},
            })

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, layout="constrained")
    for ax, (metric, title, ylim) in zip(axes.flat, METRICS):
        for run, (label, color, style) in RUNS.items():
            values = series[run]
            if not values or metric not in values[0]:
                continue
            ax.plot(
                [row["step"] for row in values],
                [row[metric] for row in values],
                color=color,
                linestyle=style,
                linewidth=1.8 if "seed43" in run else 1.4,
                label=label,
            )
        ax.set_title(title, fontsize=17, pad=9, weight="semibold")
        ax.set_xlabel("Optimizer step", fontsize=15)
        ax.set_ylabel(title, fontsize=15)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(True, alpha=0.2, linewidth=0.6)
        ax.set_xlim(0, 205)
        if ylim:
            ax.set_ylim(*ylim)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False,
               fontsize=13, columnspacing=2.0, handlelength=2.5)
    fig.suptitle("Training curves · P0 and P1 rollout seeds", fontsize=20, weight="bold")
    fig.savefig(OUTPUT, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
