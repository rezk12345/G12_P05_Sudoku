"""
Parameter tuning (Section 4.3): change one parameter at a time around the defaults and count how
often the algorithm solves two test puzzles in 10 runs each, with the normal 20 s limit for 9x9.

Run from the project folder:   python src/experiments/tune.py      (results/tuning.csv)
"""
import csv
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sudoku.genetic import GAParams, GeneticAlgorithm   # noqa: E402
from sudoku.memetic import MAParams, MemeticAlgorithm   # noqa: E402
from sudoku.puzzles import load_test_set                # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
RUNS = 10
GRID = {   # algorithm: (puzzles, {parameter: values to try})
    "GA": (["9x9 medium #1", "PE96 01"],
           {"population": [50, 150, 300], "mutation_rate": [0.3, 0.6, 0.9],
            "crossover_rate": [0.3, 0.8], "restart_after": [50, 100, 300]}),
    "MA": (["9x9 hard #1", "top95 #01"],
           {"population": [10, 25, 50, 100], "ls_steps": [5, 20, 40]}),
}


def one_run(task):
    """One tuning run: (algorithm, parameter, value, puzzle name, seed) -> result row."""
    alg, parameter, value, name, seed = task
    puzzle = {p.name: p for _, p in load_test_set()}[name]
    if alg == "GA":
        res = GeneticAlgorithm(puzzle, GAParams(time_limit=20, **{parameter: value}), seed=seed).solve()
    else:
        res = MemeticAlgorithm(puzzle, MAParams(time_limit=20, **{parameter: value}), seed=seed).solve()
    return dict(algorithm=alg, parameter=parameter, value=value, puzzle=name, seed=seed,
                solved=res.solved, time_ms=round(res.time_s * 1000, 2), generations=res.generations)


def main():
    """Run every setting on both puzzles and save results/tuning.csv."""
    tasks = [(alg, parameter, value, name, seed)
             for alg, (names, grid) in GRID.items()
             for parameter, values in grid.items() for value in values
             for name in names for seed in range(RUNS)]
    os.makedirs(OUT, exist_ok=True)
    with Pool(2) as pool:
        rows = pool.map(one_run, tasks, chunksize=1)
    with open(os.path.join(OUT, "tuning.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} tuning runs saved")


if __name__ == "__main__":
    main()
