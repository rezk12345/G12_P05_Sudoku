"""
Main experiments (Sections 4 and 5): every algorithm on every test puzzle, same time limits.

  * Backtracking: 10 timed runs per puzzle (it is deterministic, so this only averages timing noise).
  * GA and MA: 20 runs per puzzle with seeds 0-19.
  * Memory: 3 extra runs per algorithm and puzzle with tracemalloc on (it slows Python down, so these
    runs are not used for time).
Results: results/raw_runs.csv and three summary tables (by size, by size and difficulty, by puzzle).

Run from the project folder:   python src/experiments/run_experiments.py      (about 45 minutes on 2 cores)
"""
import os
import sys
import tracemalloc
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sudoku.puzzles import load_test_set   # noqa: E402
from sudoku.runner import run              # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
SHORT = {"Backtracking": "Backtracking", "Genetic algorithm": "GA", "Memetic algorithm": "MA"}
RUNS = {"Backtracking": 10, "Genetic algorithm": 20, "Memetic algorithm": 20}
MEMORY_RUNS = 3


def one_run(task):
    """One run: (algorithm, puzzle name, seed, measure memory?) -> one result row."""
    algorithm, name, seed, memory = task
    item, puzzle = next((i, p) for i, p in load_test_set() if i["name"] == name)
    if memory:
        tracemalloc.start()
    r = run(algorithm, puzzle, seed=seed)
    peak_mb = None
    if memory:
        peak_mb = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
    return dict(algorithm=SHORT[algorithm], puzzle=name, size=puzzle.n, difficulty=item["difficulty"],
                clues=item["clues"], empty=puzzle.cells.count(0), seed=seed, claimed=r.claimed, solved=r.correct,
                time_ms=r.time_ms, iterations=r.iterations, clashes_left=r.clashes,
                memory_mb=peak_mb, kind="memory" if memory else "time")


def summarise(runs, keys):
    """Mean, median, standard deviation, best and worst time, success rate and more, per group."""
    time_runs = runs[runs.kind == "time"]
    g = time_runs.groupby(keys)
    table = pd.DataFrame({
        "runs": g.size(),
        "success_pct": 100 * g.solved.mean(),
        "mean_ms": g.time_ms.mean(), "median_ms": g.time_ms.median(), "std_ms": g.time_ms.std(),
        "best_ms": g.time_ms.min(), "worst_ms": g.time_ms.max(),
        "mean_iterations": g.iterations.mean(), "mean_clashes": g.clashes_left.mean(),
    })
    table["memory_mb"] = runs[runs.kind == "memory"].groupby(keys).memory_mb.mean()
    return table.reset_index()


def main():
    """Run everything in 2 parallel processes and save the CSV files."""
    tasks = []
    for item, _ in load_test_set():
        for algorithm, n_runs in RUNS.items():
            tasks += [(algorithm, item["name"], seed, False) for seed in range(n_runs)]
            tasks += [(algorithm, item["name"], seed, True) for seed in range(MEMORY_RUNS)]
    with Pool(2) as pool:
        rows = pool.map(one_run, tasks, chunksize=1)
    runs = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    runs.to_csv(os.path.join(OUT, "raw_runs.csv"), index=False)
    summarise(runs, ["algorithm", "size"]).to_csv(os.path.join(OUT, "summary_sizes.csv"), index=False)
    summarise(runs, ["algorithm", "size", "difficulty"]).to_csv(os.path.join(OUT, "summary_size_difficulty.csv"),
                                                              index=False)
    summarise(runs, ["algorithm", "puzzle"]).to_csv(os.path.join(OUT, "summary_puzzles.csv"), index=False)
    print(f"{len(runs)} runs saved in {OUT}")


if __name__ == "__main__":
    main()
