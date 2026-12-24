"""Matrix quadratic optimization and budget sweep."""
import csv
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
STEPS = 250
RATES = np.geomspace(1e-5, 1.0, 31)
METHODS = ["GD", "Momentum", "AdamW", "Muon quintic-1", "Muon quintic-3", "Muon quintic-5", "Muon SVD"]
STYLE = dict(zip(METHODS, COLORS))
SEEDS = tuple(range(100, 106))


def write_csv(name, header, rows):
    with (FIGURES / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def exact_polar(matrix):
    u, values, vh = np.linalg.svd(matrix, full_matrices=False)
    cutoff = np.finfo(matrix.dtype).eps * max(matrix.shape) * values[0]
    active = values > cutoff
    return u[:, active] @ vh[active, :]


def ns_polar(matrix, steps):
    norm = np.linalg.norm(matrix)
    if norm == 0:
        return matrix.copy()
    x = matrix / norm
    for _ in range(steps):
        gram = x @ x.T
        x = 3.4445 * x + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ x
    return x


def quadratic_run(q, start, method, lr, steps=STEPS, record=False):
    w = start.copy()
    first = np.zeros_like(w)
    second = np.zeros_like(w)
    losses, gradients, trajectory = [], [], []
    initial_loss = 0.5 * np.sum(start * (q @ start))
    for t in range(steps + 1):
        grad = q @ w
        loss = 0.5 * np.sum(w * grad)
        if not np.isfinite(loss) or loss > initial_loss * 1e15:
            return float("inf")
        losses.append(loss / initial_loss)
        if record:
            gradients.append(np.linalg.svd(grad, compute_uv=False).sum())
            trajectory.append(w.copy())
        if t == steps:
            break
        if method == "GD":
            direction = grad
        else:
            first = 0.9 * first + 0.1 * grad
            direction = first
            if method == "AdamW":
                second = 0.999 * second + 0.001 * grad**2
                direction = (first / (1 - 0.9**(t + 1))) / (
                    np.sqrt(second / (1 - 0.999**(t + 1))) + 1e-8
                )
            elif method == "Muon SVD":
                direction = exact_polar(first)
            elif method.startswith("Muon quintic-"):
                direction = ns_polar(first, int(method[-1]))
        w -= lr * direction
    if record:
        return np.asarray(losses), np.asarray(gradients), np.asarray(trajectory)
    return float(np.mean(losses[-25:]))


def fit_rates(q, starts, methods):
    rates = {}
    for method in methods:
        scores = [np.median([quadratic_run(q, w, method, lr) for w in starts]) for lr in RATES]
        rates[method] = float(RATES[np.argmin(scores)])
    return rates


def initial_matrices(seeds, size, diagonal=False):
    for seed in seeds:
        rng = np.random.default_rng(seed)
        w = np.diag(rng.normal(size=size)) if diagonal else rng.normal(size=(size, size))
        yield w / np.linalg.norm(w)


def quadratic_experiment():
    rng = np.random.default_rng(19)
    basis, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    q = (basis * np.geomspace(1, 30, 16)) @ basis.T
    rates = fit_rates(q, list(initial_matrices([0, 1, 2], 16)), METHODS)
    test_starts = list(initial_matrices(range(100, 106), 16))
    summary = {}
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.25), layout="constrained")
    for method in METHODS:
        trials = [quadratic_run(q, w, method, rates[method], record=True) for w in test_starts]
        losses, gradients, _ = zip(*trials)
        for ax, data in zip(axes, [losses, gradients]):
            low, mid, high = np.quantile(data, [0.25, 0.5, 0.75], axis=0)
            ax.semilogy(np.maximum(mid, 1e-40), color=STYLE[method], label=method)
            ax.fill_between(np.arange(STEPS + 1), np.maximum(low, 1e-40),
                            np.maximum(high, 1e-40), color=STYLE[method], alpha=0.09)
        summary[method] = {"lr": rates[method],
                           "loss": float(np.median(np.mean(np.asarray(losses)[:, -25:], axis=1))),
                           "grad": float(np.median(np.mean(np.asarray(gradients)[:, -25:], axis=1)))}
    for ax, ylabel in zip(axes, ["Relative objective", "Gradient nuclear norm"]):
        ax.set(xlabel="Iteration", ylabel=ylabel)
        ax.grid(alpha=.18)
    axes[1].legend(fontsize=7.2, loc="lower left", frameon=False)
    fig.savefig(FIGURES / "convergence.png", dpi=300)
    plt.close(fig)

    q2 = np.diag([1., 12.])
    methods2 = ["GD", "Momentum", "AdamW", "Muon quintic-5"]
    rates2 = fit_rates(q2, list(initial_matrices([0, 1, 2], 2, diagonal=True)), methods2)
    initial = np.diag([.8, .6])
    fig, ax = plt.subplots(figsize=(5.9, 3.9), layout="constrained")
    points = np.linspace(-.25, .94, 200)
    y_points = np.linspace(-.44, .74, 200)
    x, y = np.meshgrid(points, y_points)
    ax.contour(x, y, .5 * (x*x + 12*y*y), levels=[.012,.032,.08,.18,.4,.8,1.6,2.5],
               colors="#c0cbd5", linewidths=.8)
    for method in methods2:
        _, _, path = quadratic_run(q2, initial, method, rates2[method], steps=35, record=True)
        ax.plot(path[:, 0, 0], path[:, 1, 1], "o-", color=STYLE[method], ms=2.4, lw=1.5,
                label=f"{method} ({rates2[method]:.3g})")
    ax.scatter([0, .8], [0, .6], color="#1d2938", s=22, zorder=8)
    ax.set(xlabel="$w_{11}$", ylabel="$w_{22}$", xlim=(-.25,.94), ylim=(-.44,.74))
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(FIGURES / "trajectory.png", dpi=300)
    plt.close(fig)
    return summary


def budget_experiment():
    rng = np.random.default_rng(19)
    basis, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    budgets = (64, 128, 256, 512, 1024, 2048)
    starts = list(initial_matrices(SEEDS, 16))
    rows = []
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for condition in (10, 30, 100):
        q = (basis * np.geomspace(1, condition, 16)) @ basis.T
        for h in (0.05, 0.1):
            curves = []
            for budget in budgets:
                lr = h / np.sqrt(budget)
                values = []
                for seed, start in zip(SEEDS, starts):
                    _, grad, _ = quadratic_run(
                        q, start, "Muon quintic-5", lr, steps=budget, record=True)
                    # The theorem averages W_0 through W_(T-1).
                    value = float(np.mean(grad[:-1]))
                    values.append(value)
                    rows.append((condition, h, budget, seed, lr, value))
                curves.append(values)
            lo, mid, hi = np.quantile(curves, [.25, .5, .75], axis=1)
            line, = ax.loglog(budgets, mid, "o-", ms=3, label=f"condition={condition}, h={h}")
            ax.fill_between(budgets, lo, hi, color=line.get_color(), alpha=.12)
    anchor = mid[0] * np.sqrt(np.asarray(budgets[0]) / budgets)
    ax.loglog(budgets, anchor, "--", color="gray", label="Reference slope -1/2")
    ax.set(xlabel="Iteration budget", ylabel="Mean gradient nuclear norm")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(FIGURES / "budget.png", dpi=300)
    plt.close(fig)
    write_csv("budget.csv", ["condition", "h", "budget", "seed", "lr",
                            "mean_gradient_nuclear_norm"], rows)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    values = quadratic_experiment()
    (FIGURES / "quadratic.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    budget_experiment()
    print(f"Results: {FIGURES}")
