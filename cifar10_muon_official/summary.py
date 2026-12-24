"""Summarize the completed paired runs and draw verification curves."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import METHODS, TEST_SEEDS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path("runs_official"))
parser.add_argument("--target", type=float, help="Validation accuracy target in [0, 1]")
args = parser.parse_args()
selected = json.loads((args.out / "selected.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
rows = []
for method in METHODS:
    series, scores, hit_steps, hit_seconds = [], [], [], []
    for seed in TEST_SEEDS:
        folder = args.out / "final" / f"{method}_{seed}_{selected[method]:g}"
        result = json.loads((folder / "metrics.json").read_text())
        scores.append(result["test_accuracy"])
        with (folder / "history.csv").open() as stream:
            values = [{key: float(value) for key, value in row.items()}
                      for row in csv.DictReader(stream)]
        series.append(values)
        hit = next((v for v in values if args.target is not None
                    and v["val_accuracy"] >= args.target), None)
        if hit is not None:
            hit_steps.append(hit["step"])
            hit_seconds.append(hit["elapsed_seconds"])
    accuracy = np.array([[v["val_accuracy"] for v in run] for run in series])
    mean, sd = accuracy.mean(0), accuracy.std(0, ddof=1)
    for ax, key in zip(axes, ("step", "elapsed_seconds")):
        x = np.mean([[v[key] for v in run] for run in series], axis=0)
        line, = ax.plot(x, 100 * mean, label=method)
        ax.fill_between(x, 100 * (mean - sd), 100 * (mean + sd),
                        color=line.get_color(), alpha=.15)
    rows.append((method, selected[method], np.mean(scores), np.std(scores, ddof=1),
                 len(hit_steps) if args.target is not None else "",
                 np.mean(hit_steps) if hit_steps else "",
                 np.mean(hit_seconds) if hit_seconds else ""))
for ax, xlabel in zip(axes, ("Optimizer steps", "Elapsed seconds (epoch mean)")):
    ax.set(xlabel=xlabel, ylabel="Validation accuracy (%)")
    ax.grid(alpha=.2)
axes[0].legend()
fig.savefig(args.out / "validation.pdf")
with (args.out / "summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("method", "lr", "mean_test_accuracy", "sample_sd", "target_hits",
                     "mean_steps_among_hits", "mean_seconds_among_hits"))
    writer.writerows(rows)
