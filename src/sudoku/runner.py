"""
Runs any of the three algorithms in the same way, for the GUI and for the experiments.

Every run uses the same time limit for a given grid size (the fair stopping rule, Section 4.3)
and its result is checked by check_solution before it is reported as solved.
"""
from .backtracking import Backtracking
from .board import check_solution, count_clashes, show
from .genetic import GAParams, GeneticAlgorithm
from .memetic import MAParams, MemeticAlgorithm

ALGORITHMS = ["Backtracking", "Genetic algorithm", "Memetic algorithm"]
TIME_LIMITS = {4: 10.0, 6: 10.0, 9: 20.0}          # seconds per run, the same for all three algorithms


class RunResult:
    """The same summary for every algorithm."""

    def __init__(self, algorithm, puzzle, grid, solved, time_ms, iterations, unit, seed):
        """Store the run and check its grid with check_solution."""
        self.algorithm = algorithm
        self.puzzle = puzzle
        self.grid = grid
        self.time_ms = time_ms
        self.iterations = iterations          # backtracking: search nodes; GA and MA: generations
        self.unit = unit
        self.seed = seed
        self.claimed = solved                     # what the algorithm itself reported
        problem = check_solution(puzzle, grid)
        self.correct = solved and problem == ""   # solved AND passes the independent rule check
        self.clashes = count_clashes(puzzle, grid) if grid else None

    def row(self):
        """One line for the results table and the CSV export."""
        return {"algorithm": self.algorithm, "puzzle": self.puzzle.name, "size": f"{self.puzzle.n}x{self.puzzle.n}",
                "solved": self.correct, "time_ms": round(self.time_ms, 2), "iterations": self.iterations,
                "iteration_unit": self.unit, "clashes_left": self.clashes, "seed": self.seed,
                "solution": self.puzzle.text() if self.grid is None else "".join(map(str, self.grid))}

    def text(self):
        """The final grid as text, for downloading."""
        return show(self.puzzle, self.grid or self.puzzle.cells)


def run(algorithm, puzzle, seed=0, on_progress=None, progress_every=1):
    """Run one algorithm on one puzzle.

    on_progress(grid, info) is called while the algorithm works (for the GUI); info is a dict with
    the current numbers (search nodes, or generation and clashes).
    """
    limit = TIME_LIMITS[puzzle.n]
    if algorithm == "Backtracking":
        step = None
        if on_progress:
            def step(grid, res):
                """Pass the backtracking progress to the GUI."""
                on_progress(grid, {"search nodes": res.nodes, "backtracks": res.backtracks})
        res = Backtracking(puzzle, max_solutions=1, time_limit=limit, on_step=step,
                           step_every=progress_every).solve()
        return RunResult(algorithm, puzzle, res.grid, res.solved, res.time_s * 1000, res.nodes,
                         "search nodes", None)

    if algorithm == "Genetic algorithm":
        solver_class, params = GeneticAlgorithm, GAParams(time_limit=limit)
    elif algorithm == "Memetic algorithm":
        solver_class, params = MemeticAlgorithm, MAParams(time_limit=limit)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    gen = None
    if on_progress:
        def gen(generation, grid, best, mean):
            """Pass the GA/MA progress to the GUI."""
            if generation % progress_every == 0:
                on_progress(grid, {"generation": generation, "best clashes": best, "mean clashes": round(mean, 2)})
    res = solver_class(puzzle, params, seed=seed, on_generation=gen).solve()
    return RunResult(algorithm, puzzle, res.grid, res.solved, res.time_s * 1000, res.generations,
                     "generations", seed)
