"""Plot the per-epoch training loss from completed CIFAR-10 runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs_official"))
    root = parser.parse_args().out
    selected = json.loads((root / "selected.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True, layout="constrained")
    for method, name in (("sgd", "SGD + Momentum"), ("adamw", "AdamW"),
                         ("muon", "Muon + AdamW")):
        histories = []
        for seed in (221, 222, 223):
            folder = root / "final" / f"{method}_{seed}_{selected[method]:g}"
            if not (folder / "metrics.json").is_file():
                parser.error(f"Run has not finished: {folder}")
            with (folder / "history.csv").open(newline="") as stream:
                histories.append(list(csv.DictReader(stream)))
        loss = np.array([[float(row["train_loss"]) for row in run] for run in histories])
        mean, sd = loss.mean(0), loss.std(0, ddof=1)
        for ax, key in zip(axes, ("step", "elapsed_seconds")):
            x = np.mean([[float(row[key]) for row in run] for run in histories], axis=0)
            line, = ax.plot(x, mean, label=name)
            ax.fill_between(x, np.maximum(0, mean - sd), mean + sd,
                            color=line.get_color(), alpha=.15)
    for ax, label in zip(axes, ("Optimizer steps", "Elapsed seconds (epoch mean)")):
        ax.set_xlabel(label)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Training cross-entropy")
    axes[0].legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(root / f"training_loss.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
