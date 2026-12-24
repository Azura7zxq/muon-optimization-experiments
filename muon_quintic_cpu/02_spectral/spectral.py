"""Singular values during quintic Newton–Schulz iteration."""
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURES = Path(__file__).resolve().parent / "results"
COLORS = ["#657185", "#d08218", "#8b5ba1", "#94b4d9", "#1763ab", "#008777", "#24292f"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def quintic(s):
    return 3.4445*s - 4.7750*s**3 + 2.0315*s**5


def mapping_plot():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), layout="constrained")
    initial = np.linspace(0, 1, 1001)
    axes[0].plot(initial, 1.5*initial - .5*initial**3, label="Cubic", color=COLORS[0])
    axes[0].plot(initial, quintic(initial), label="Quintic", color=COLORS[4])
    axes[0].plot(initial, initial, "--", color="#888888", label="Identity")
    axes[0].set_title("One step")
    initial = np.geomspace(.001, 1, 1201)
    cubic, tuned = initial.copy(), initial.copy()
    for _ in range(5):
        cubic = 1.5*cubic - .5*cubic**3
        tuned = quintic(tuned)
    axes[1].semilogx(initial, cubic, label="Cubic", color=COLORS[0])
    axes[1].semilogx(initial, tuned, label="Quintic", color=COLORS[4])
    axes[1].axhline(1, color="#888888", ls="--", label="Exact polar factor")
    axes[1].set_title("Five steps")
    for ax in axes:
        ax.set(xlabel="Initial singular value", ylim=(0, 1.28))
        ax.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Output singular value")
    fig.savefig(FIGURES / "polynomial-mapping.png", dpi=300)
    plt.close(fig)


def spectral_experiment():
    matrix = np.diag([9., 1., .1])
    values = np.diag(matrix) / np.linalg.norm(matrix)
    history = [values.copy()]
    for _ in range(5):
        values = quintic(values)
        history.append(values.copy())
    history = np.asarray(history)
    fig, ax = plt.subplots(figsize=(6.2, 3.05), layout="constrained")
    for i, initial in enumerate(np.diag(matrix)):
        ax.plot(history[:, i], "o-", label=f"original value: {initial:g}", color=COLORS[i + 3], ms=3)
    ax.axhline(1, ls="--", color="#8b9299", lw=.9)
    ax.set(xlabel="Inner Newton–Schulz step", ylabel="Singular value", ylim=(0,1.25),
           xticks=np.arange(6))
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=.18)
    fig.savefig(FIGURES / "singular-values.png", dpi=300)
    plt.close(fig)
    return {str(t): history[t].tolist() for t in range(6)}


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    values = spectral_experiment()
    mapping_plot()
    (FIGURES / "spectral.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {FIGURES}")
