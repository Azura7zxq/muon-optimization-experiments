"""Long-tail associative memory with matched loss."""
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


def tail_state(w, embedding, proportions):
    logits = embedding.T @ w
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    correct = np.diag(probs)
    loss = float(-proportions @ (np.diag(logits) - np.log(exp.sum(axis=1))))
    grad = embedding @ (proportions[:, None] * (probs - np.eye(len(w))))
    return loss, correct, grad


def direction_of(grad, method):
    if method == "GD":
        return grad
    if method == "SignGD":
        return np.sign(grad)
    return exact_polar(grad)


def tail_experiment():
    k = 20
    proportions = np.r_[np.repeat(.8 / 4, 4), np.repeat(.2 / 16, 16)]
    mixed, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(k,k)))
    sources = {"One-hot": np.eye(k), "Rotated": mixed}
    methods = {"GD": COLORS[0], "SignGD": COLORS[2], "Muon SVD": COLORS[5]}
    fig, axes = plt.subplots(1, 2, figsize=(8.3,3.25), layout="constrained")
    results = {}
    for ax, (name, emb) in zip(axes, sources.items()):
        results[name] = {}
        for method, color in methods.items():
            zero = np.zeros((k,k))
            start_dir = direction_of(tail_state(zero, emb, proportions)[2], method)
            lo, hi = 0., 1.
            while tail_state(-hi * start_dir, emb, proportions)[0] > 2.5:
                hi *= 2
            for _ in range(45):
                mid = (lo+hi)/2
                if tail_state(-mid * start_dir, emb, proportions)[0] > 2.5:
                    lo = mid
                else:
                    hi = mid
            lr = (lo+hi)/2
            w = zero.copy()
            curves = []
            for t in range(61):
                loss, correct, grad = tail_state(w, emb, proportions)
                curves.append([loss, correct[:4].mean(), correct[4:].mean()])
                if t == 60:
                    break
                w -= lr * direction_of(grad, method)
            curves = np.asarray(curves)
            results[name][method] = {"lr":lr, "step1":curves[1].tolist(), "step20":curves[20].tolist()}
            ax.plot(curves[:, 1], color=color, lw=1.6, label=method)
            ax.plot(curves[:, 2], color=color, lw=1.6, ls="--")
        ax.set(xlabel="Iteration", title=f"{name} embeddings", ylim=(0,1.03))
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Mean correct-class probability")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right", title="Solid: head / dashed: tail",
                   title_fontsize=8)
    fig.savefig(FIGURES / "tail-learning.png", dpi=300)
    plt.close(fig)
    return results


def run_memory(embedding, proportions, method):
    w = np.zeros_like(embedding)
    first, second = w.copy(), w.copy()

    def update(grad, step):
        if method != "AdamW-0":
            return direction_of(grad, method)
        first[:] = .9 * first + .1 * grad
        second[:] = .999 * second + .001 * grad**2
        return (first / (1 - .9**step)) / (np.sqrt(second / (1 - .999**step)) + 1e-8)

    _, _, grad = tail_state(w, embedding, proportions)
    initial = update(grad, 1)
    first.fill(0)
    second.fill(0)
    lo, hi = 0., 1.
    while tail_state(-hi * initial, embedding, proportions)[0] > 2.5:
        hi *= 2
        if hi > 1e6:
            raise RuntimeError(f"Could not bracket the target loss for {method}")
    for _ in range(48):
        mid = (lo + hi) / 2
        if tail_state(-mid * initial, embedding, proportions)[0] > 2.5:
            lo = mid
        else:
            hi = mid
    lr = (lo + hi) / 2
    rows = []
    for t in range(61):
        loss, correct, grad = tail_state(w, embedding, proportions)
        rows.append((loss, correct[:4].mean(), correct[4:].mean()))
        if t < 60:
            w -= lr * update(grad, t + 1)
    if not np.isclose(rows[1][0], 2.5, atol=1e-10, rtol=0):
        raise RuntimeError(f"First-step loss failed to match for {method}")
    return lr, np.asarray(rows)


def first_crossing(curve, target):
    """Interpolate between the first consecutive iterates crossing a loss level."""
    indices = np.flatnonzero(curve[:, 0] <= target + 1e-10)
    if not len(indices):
        raise ValueError("Target loss was not reached")
    i = indices[0]
    if i == 0 or abs(curve[i, 0] - target) < 1e-10:
        return curve[i, 1:]
    a, b = curve[i - 1], curve[i]
    weight = (a[0] - target) / (a[0] - b[0])
    return a[1:] + weight * (b[1:] - a[1:])


def memory_experiment():
    weights = np.r_[np.repeat(.2, 4), np.repeat(.0125, 16)]
    encodings = [("one_hot", 0, np.eye(20))]
    for seed in (7, 8, 9, 10, 11):
        rotation, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(20, 20)))
        encodings.append(("rotated", seed, rotation))
    methods = ("GD", "SignGD", "AdamW-0", "Muon SVD")
    curves, rows = {}, []
    for encoding, seed, embedding in encodings:
        for method in methods:
            lr, curve = run_memory(embedding, weights, method)
            curves[encoding, seed, method] = curve
            for t, (loss, head, tail) in enumerate(curve):
                rows.append((encoding, seed, method, lr, t, loss, head, tail, head - tail))
    write_csv("tail_steps.csv", ["encoding", "seed", "method", "lr", "step", "loss",
                                "head_probability", "tail_probability", "head_minus_tail"], rows)

    common_floor = max(curve[:, 0].min() for curve in curves.values())
    targets = np.linspace(2.5, common_floor, 50)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6), layout="constrained")
    for col, encoding in enumerate(("one_hot", "rotated")):
        for method in methods:
            group = []
            for kind, seed, _ in encodings:
                if kind != encoding:
                    continue
                values = []
                for target in targets:
                    head, tail = first_crossing(curves[kind, seed, method], target)
                    values.append((tail, head - tail))
                    rows.append((kind, seed, method, target, head, tail, head - tail))
                group.append(values)
            lo, mid, hi = np.quantile(group, [.25, .5, .75], axis=0)
            for row, ax in enumerate(axes[:, col]):
                line, = ax.plot(targets, mid[:, row], label=method)
                ax.fill_between(targets, lo[:, row], hi[:, row], color=line.get_color(), alpha=.15)
        axes[0, col].set_title(encoding.replace("_", " ").title())
        for ax in axes[:, col]:
            ax.set_xlim(targets[0], targets[-1])
        axes[1, col].set_xlabel("Matched total loss")
    axes[0, 0].set_ylabel("Tail correct-class probability")
    axes[1, 0].set_ylabel("Head minus tail probability")
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES / "tail-matched-loss.png", dpi=300)
    plt.close(fig)
    write_csv("tail_matched_loss.csv", ["encoding", "seed", "method", "target_loss",
                                       "head_probability", "tail_probability", "head_minus_tail"], rows)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    values = tail_experiment()
    (FIGURES / "tail.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    memory_experiment()
    print(f"Results: {FIGURES}")
