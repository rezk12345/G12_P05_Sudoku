"""
Backtracking search with forward checking and the MRV rule.

Idea (Section 3.1 of the report):
  * every empty cell keeps a set of candidates: the digits not yet used by its peers;
  * MRV (minimum remaining values): always fill the empty cell with the FEWEST candidates;
  * forward checking: after placing a digit, remove it from the candidates of the empty peers;
    if a peer is left with no candidate, this choice cannot work, so undo it at once;
  * when every digit of a cell fails, go back (backtrack) to the previous cell.

Finding one solution does not prove it is the only one. With max_solutions=2 the search continues
after the first solution: if it finds no second one, the puzzle has exactly one solution.
"""
import time


class BacktrackingResult:
    """What one backtracking run returns."""

    def __init__(self):
        """Start with an empty result; solve() fills it in."""
        self.solved = False        # True if at least one solution was found
        self.grid = None           # the first solution (flat list), or None
        self.solutions = 0         # number of solutions found (at most max_solutions)
        self.nodes = 0             # digits tried = search nodes (the iteration count)
        self.backtracks = 0        # digits that had to be taken back
        self.time_s = 0.0
        self.timed_out = False


class Backtracking:
    """Solve a puzzle by backtracking with forward checking and MRV."""

    def __init__(self, puzzle, max_solutions=1, time_limit=60.0, on_step=None, step_every=1):
        """
        puzzle         the Puzzle to solve
        max_solutions  stop after this many solutions (2 = check that the solution is unique)
        time_limit     seconds before the search gives up
        on_step        optional function(grid, result) called while searching, to show progress
        step_every     call on_step every this many nodes
        """
        self.p = puzzle
        self.max_solutions = max_solutions
        self.time_limit = time_limit
        self.on_step = on_step
        self.step_every = step_every

    def solve(self):
        """Run the search and return a BacktrackingResult."""
        p = self.p
        self.grid = list(p.cells)
        self.result = BacktrackingResult()
        # candidates of every empty cell: all digits minus the clues among its peers
        self.cand = [None] * len(self.grid)
        for i, v in enumerate(self.grid):
            if v == 0:
                used = {self.grid[j] for j in p.peers[i]}
                self.cand[i] = set(range(1, p.n + 1)) - used
        self.start = time.perf_counter()
        self.search()
        self.result.time_s = time.perf_counter() - self.start
        return self.result

    def pick_cell(self):
        """MRV: the empty cell with the fewest candidates, or None if the grid is full."""
        best, best_count = None, None
        for i, v in enumerate(self.grid):
            if v == 0 and (best is None or len(self.cand[i]) < best_count):
                best, best_count = i, len(self.cand[i])
        return best

    def search(self):
        """Fill the grid recursively. Returns True when the search must stop (enough solutions or time-out)."""
        res = self.result
        cell = self.pick_cell()
        if cell is None:                                   # no empty cell left: a solution
            res.solutions += 1
            if res.grid is None:
                res.grid = list(self.grid)
                res.solved = True
            return res.solutions >= self.max_solutions

        for digit in sorted(self.cand[cell]):
            res.nodes += 1
            if res.nodes % 1000 == 0 and time.perf_counter() - self.start > self.time_limit:
                res.timed_out = True
                return True

            # place the digit and remove it from the candidates of the empty peers (forward checking)
            self.grid[cell] = digit
            changed = []
            dead_end = False
            for j in self.p.peers[cell]:
                if self.grid[j] == 0 and digit in self.cand[j]:
                    self.cand[j].remove(digit)
                    changed.append(j)
                    if not self.cand[j]:
                        dead_end = True                    # a peer has no digit left
            if self.on_step and res.nodes % self.step_every == 0:
                self.on_step(self.grid, res)

            if not dead_end and self.search():
                return True

            # undo the digit and try the next one
            for j in changed:
                self.cand[j].add(digit)
            self.grid[cell] = 0
            res.backtracks += 1
        return False


def solve(puzzle, time_limit=60.0):
    """Find one solution (convenience function)."""
    return Backtracking(puzzle, max_solutions=1, time_limit=time_limit).solve()


def count_solutions(puzzle, limit=2, time_limit=60.0):
    """Count the solutions, stopping at `limit`. A result of 1 with limit=2 proves the solution is unique.

    Raises TimeoutError if the time limit stops the search first, because an unfinished count proves nothing.
    """
    res = Backtracking(puzzle, max_solutions=limit, time_limit=time_limit).solve()
    if res.timed_out:
        raise TimeoutError(f"Search stopped after {time_limit} s with {res.solutions} solution(s) found.")
    return res.solutions
