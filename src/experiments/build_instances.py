"""
Builds data/instances.json, the fixed test set used in every experiment (Section 4.1).

  * 27 generated puzzles: 4x4, 6x6 and 9x9, each easy, medium and hard, 3 of each (fixed seeds);
  * 6 public 9x9 puzzles: the first 3 of Project Euler problem 96 and the first 3 of Norvig's top95.
Every puzzle is checked to have exactly one solution.

Run from the project folder:   python src/experiments/build_instances.py
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sudoku.backtracking import count_solutions   # noqa: E402
from sudoku.board import BOX_SHAPES, Puzzle, parse  # noqa: E402
from sudoku.puzzles import DATA                    # noqa: E402

CLUE_SHARE = {"easy": 0.55, "medium": 0.45, "hard": 0.0}   # share of cells kept; hard = as few as possible


def full_grid(n, rng):
    """A random complete grid: a standard valid pattern, then shuffles that keep it valid."""
    br, bc = BOX_SHAPES[n]
    # pattern: row r is the first row shifted; it is a valid Sudoku for any box shape
    base = [[(bc * (r % br) + r // br + c) % n + 1 for c in range(n)] for r in range(n)]
    # shuffle the bands, the rows inside each band, the stacks and the columns inside each stack
    bands = rng.sample(range(n // br), n // br)
    rows = [b * br + r for b in bands for r in rng.sample(range(br), br)]
    stacks = rng.sample(range(n // bc), n // bc)
    cols = [s * bc + c for s in stacks for c in rng.sample(range(bc), bc)]
    digits = rng.sample(range(1, n + 1), n)              # rename the digits
    return [digits[base[r][c] - 1] for r in rows for c in cols]


def make_puzzle(n, difficulty, seed):
    """Remove clues one by one in random order, keeping only removals that leave exactly one solution."""
    rng = random.Random(seed * 1000 + n)
    cells = full_grid(n, rng)
    target = round(CLUE_SHARE[difficulty] * n * n)
    order = rng.sample(range(n * n), n * n)
    for i in order:
        if sum(1 for v in cells if v) <= target:
            break
        keep, cells[i] = cells[i], 0
        try:
            unique = count_solutions(Puzzle(cells), limit=2, time_limit=60) == 1
        except TimeoutError:
            unique = False
        if not unique:
            cells[i] = keep                              # this clue is needed for a unique solution
    return Puzzle(cells, f"{n}x{n} {difficulty} #{seed}")


def public_puzzles():
    """The first 3 Project Euler 96 grids and the first 3 top95 puzzles."""
    out = []
    with open(os.path.join(DATA, "public", "project_euler_96.txt"), encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    for k in range(3):                                   # each grid = a "Grid NN" line + 9 rows
        out.append(("public-moderate", "Project Euler 96",
                    parse("".join(lines[k * 10 + 1:k * 10 + 10]), f"PE96 {k + 1:02d}")))
    with open(os.path.join(DATA, "public", "norvig_top95.txt"), encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    for k in range(3):
        out.append(("public-hard", "Norvig top95", parse(lines[k], f"top95 #{k + 1:02d}")))
    return out


def main():
    """Make the test set, check every puzzle is unique, and save it."""
    items = []
    for n in (4, 6, 9):
        for difficulty in ("easy", "medium", "hard"):
            for seed in (1, 2, 3):
                p = make_puzzle(n, difficulty, seed)
                items.append(dict(name=p.name, size=n, difficulty=difficulty, source="generated", seed=seed,
                                  clues=sum(1 for v in p.cells if v), text=p.text()))
    for difficulty, source, p in public_puzzles():
        items.append(dict(name=p.name, size=9, difficulty=difficulty, source=source, seed=None,
                          clues=sum(1 for v in p.cells if v), text=p.text()))
    for item in items:
        assert count_solutions(parse(item["text"]), limit=2, time_limit=300) == 1, item["name"]
    with open(os.path.join(DATA, "instances.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, indent=1)
    for item in items:
        print(f"{item['name']:<18} {item['clues']:>3} clues")


if __name__ == "__main__":
    main()
