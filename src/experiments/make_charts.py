"""
Charts for the report (300 dpi PNG files in results/figures), drawn from the CSV files of
run_experiments.py and tune.py. All three algorithms use the same axes and colours.

Run from the project folder:   python src/experiments/make_charts.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sudoku.genetic import GAParams, GeneticAlgorithm   # noqa: E402
from sudoku.memetic import MAParams, MemeticAlgorithm   # noqa: E402
from sudoku.puzzles import load_test_set                # noqa: E402
from sudoku.runner import TIME_LIMITS                   # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
FIG = os.path.join(RESULTS, "figures")
ALGS = ["Backtracking", "GA", "MA"]
LABEL = {"Backtracking": "Backtracking", "GA": "Genetic algorithm", "MA": "Memetic algorithm"}
COLOR = {"Backtracking": "#257de0", "GA": "#f47230", "MA": "#00b894"}
MARK = {"Backtracking": "o", "GA": "s", "MA": "^"}
SIZES = [4, 6, 9]
GROUPS = [(4, "easy"), (4, "medium"), (4, "hard"), (6, "easy"), (6, "medium"), (6, "hard"), (9, "easy"),
          (9, "medium"), (9, "hard"), (9, "public-moderate"), (9, "public-hard")]
GROUP_NAME = {"public-moderate": "PE96", "public-hard": "top95"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#9a9a9a", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": "#e3e3e3", "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "lines.linewidth": 2.0, "lines.markersize": 6.5,
})


def save(fig, name):
    """Save a figure as a 300-dpi PNG."""
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def time_vs_size(t):
    """Median time per run against grid size, with the middle 50% of runs as a band."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for a in ALGS:
        g = t[t.algorithm == a].groupby("size").time_ms
        med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
        ax.fill_between(SIZES, q1.loc[SIZES], q3.loc[SIZES], color=COLOR[a], alpha=0.15, lw=0)
        ax.plot(SIZES, med.loc[SIZES], marker=MARK[a], color=COLOR[a], label=LABEL[a])
    ax.plot(SIZES, [TIME_LIMITS[n] * 1000 for n in SIZES], ls="--", lw=1.2, color="#666666", label="Time limit")
    ax.set(yscale="log", xticks=SIZES, xticklabels=[f"{n}×{n}" for n in SIZES], xlabel="Grid size",
           ylabel="Median time per run (ms, log scale)")
    ax.legend(loc="upper left")
    save(fig, "time_vs_size.png")


def success_rate(t):
    """Share of runs solved in every puzzle group."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(GROUPS))
    for k, a in enumerate(ALGS):
        vals = [100 * t[(t.algorithm == a) & (t["size"] == n) & (t.difficulty == d)].solved.mean() for n, d in GROUPS]
        ax.bar(x + (k - 1) * 0.27, vals, width=0.25, color=COLOR[a], label=LABEL[a])
    ax.set_xticks(x, [f"{n}×{n}\n{GROUP_NAME.get(d, d)}" for n, d in GROUPS], fontsize=8)
    ax.set(ylabel="Runs solved (%)", ylim=(0, 108))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3)
    save(fig, "success_rate.png")


def memory_and_quality(t, m):
    """Left: mean peak memory by size. Right: mean clashes left at the end of a run."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for a in ALGS:
        mem = m[m.algorithm == a].groupby("size").memory_mb.mean()
        ax1.plot(SIZES, mem.loc[SIZES], marker=MARK[a], color=COLOR[a], label=LABEL[a])
        q = t[t.algorithm == a].groupby("size").clashes_left.mean()
        ax2.plot(SIZES, q.loc[SIZES], marker=MARK[a], color=COLOR[a], label=LABEL[a])
    ax1.set(yscale="log", title="Memory", ylabel="Mean peak memory (MB, log scale)")
    ax2.set(title="Solution quality", ylabel="Mean clashes left (0 = solved)")
    for ax in (ax1, ax2):
        ax.set(xticks=SIZES, xticklabels=[f"{n}×{n}" for n in SIZES], xlabel="Grid size")
    ax1.legend(loc="upper left", fontsize=8)
    save(fig, "memory_quality.png")


def complexity(t):
    """Left: backtracking search nodes against empty cells. Right: time per generation against cells."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3))
    bt = t[t.algorithm == "Backtracking"].groupby(["puzzle", "size", "empty"]).iterations.mean().reset_index()
    for n, mk in zip(SIZES, ["o", "s", "D"]):
        d = bt[bt["size"] == n]
        ax1.scatter(d["empty"], d.iterations, marker=mk, s=28, color=COLOR["Backtracking"], alpha=0.8,
                    label=f"{n}×{n}", edgecolor="white", linewidth=0.6)
    k = np.array([bt["empty"].min(), bt["empty"].max()])
    ax1.plot(k, k, ls="--", lw=1.2, color="#666666", label="nodes = empty cells")
    ax1.set(xscale="log", yscale="log", xlabel="Empty cells k (log)", ylabel="Search nodes (log)",
            title="Backtracking")
    ax1.xaxis.set_minor_locator(plt.NullLocator())
    ax1.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
    ax1.legend(fontsize=8)
    for a in ("GA", "MA"):
        d = t[(t.algorithm == a) & (t.iterations >= 10)]
        per_gen = (d.time_ms / d.iterations).groupby(d["size"]).median()
        cells = np.array(per_gen.index) ** 2
        slope = np.polyfit(np.log(cells), np.log(per_gen.values), 1)[0]
        ax2.plot(cells, per_gen.values, marker=MARK[a], color=COLOR[a], label=f"{LABEL[a]} (slope {slope:.2f})")
    ax2.set(xscale="log", yscale="log", xlabel="Cells N² (log)", ylabel="Median ms per generation (log)",
            title="GA and MA")
    ax2.xaxis.set_minor_locator(plt.NullLocator())
    ax2.yaxis.set_minor_locator(plt.NullLocator())
    ax2.set_xticks([36, 81], ["36 (6×6)", "81 (9×9)"])
    ax2.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax2.set_ylim(0.8, 10)
    ax2.legend(fontsize=8)
    save(fig, "complexity.png")


def convergence():
    """Best clashes per generation for one GA and one MA run (seed 0) on three 9x9 puzzles."""
    puzzles = {p.name: p for _, p in load_test_set()}
    names = ["9x9 medium #1", "9x9 hard #1", "top95 #01"]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=True)
    for ax, name in zip(axes, names):
        for a, cls, prm in (("GA", GeneticAlgorithm, GAParams(time_limit=20)),
                            ("MA", MemeticAlgorithm, MAParams(time_limit=20))):
            res = cls(puzzles[name], prm, seed=0).solve()
            ax.plot(range(1, len(res.history) + 1), res.history, color=COLOR[a], lw=1.6, label=LABEL[a])
        ax.set(xscale="log", title=name, xlabel="Generation (log)")
    axes[0].set_ylabel("Best clashes")
    axes[0].legend(fontsize=8)
    save(fig, "convergence.png")


def tuning():
    """Share of tuning runs solved for every parameter value (the chosen value is marked)."""
    d = pd.read_csv(os.path.join(RESULTS, "tuning.csv"))
    chosen = {"population": None, "mutation_rate": 0.9, "crossover_rate": 0.8, "restart_after": 100, "ls_steps": 20}
    chosen_pop = {"GA": GAParams().population, "MA": MAParams().population}
    panels = [(a, p) for a in ("GA", "MA") for p in d[d.algorithm == a].parameter.unique()]
    fig, axes = plt.subplots(1, len(panels), figsize=(1.6 * len(panels) + 0.6, 2.6), sharey=True)
    for ax, (a, p) in zip(axes, panels):
        s = d[(d.algorithm == a) & (d.parameter == p)].groupby("value").solved.mean() * 100
        best = chosen_pop[a] if p == "population" else chosen[p]
        colors = [COLOR[a] if float(v) == float(best) else "#c9c9c9" for v in s.index]
        ax.bar([f"{v:g}" for v in s.index], s.values, color=colors)
        ax.set_title(f"{a}: {p.replace('_', ' ')}", fontsize=8.5)
        ax.tick_params(axis="x", labelsize=7.5)
    axes[0].set_ylabel("Runs solved (%)")
    save(fig, "tuning.png")


def main():
    """Draw every chart."""
    runs = pd.read_csv(os.path.join(RESULTS, "raw_runs.csv"))
    t, m = runs[runs.kind == "time"], runs[runs.kind == "memory"]
    time_vs_size(t)
    success_rate(t)
    memory_and_quality(t, m)
    complexity(t)
    convergence()
    if os.path.exists(os.path.join(RESULTS, "tuning.csv")):
        tuning()
    print("charts saved in", FIG)


if __name__ == "__main__":
    main()
