"""
Memetic algorithm (MA) for Sudoku (Section 3.3 of the report).

The MA is the genetic algorithm plus a local search that improves every new grid:
  repeat `ls_steps` times:
      1. find the empty cells whose digit is repeated in their row or column ("conflicted" cells);
      2. pick one of them at random;
      3. try swapping it with every other empty cell of the same box and measure the change in cost;
      4. make the best swap if it does not increase the cost (equal is allowed, so the search can
         move across flat areas); otherwise stop.
A swap inside a box keeps the box correct and never touches a clue.
A swap only changes two rows and two columns, so only those are re-counted to get the change in cost.
"""
from .genetic import GAParams, GeneticAlgorithm


class MAParams(GAParams):
    """MA settings: the GA settings plus the local-search length. Defaults are the tuned values."""

    def __init__(self, population=25, ls_steps=20, **ga_settings):
        """Store the MA settings; any GA setting can also be given (e.g. time_limit=20)."""
        super().__init__(population=population, **ga_settings)
        self.ls_steps = ls_steps            # local-search steps per child


class MemeticAlgorithm(GeneticAlgorithm):
    """The GA with improve() replaced by a conflict-directed local search."""

    name = "Memetic algorithm"

    def default_params(self):
        """Tuned settings for the MA."""
        return MAParams()

    def missing_in(self, grid, units):
        """Cost of some rows/columns only: how many digits are missing in them."""
        n = self.p.n
        return sum(n - len({grid[i] for i in unit}) for unit in units)

    def conflicted_cells(self, grid):
        """Empty cells (in boxes where a swap is possible) whose digit appears again in their row or column."""
        n = self.p.n
        row_count = [[0] * (n + 1) for _ in range(n)]
        col_count = [[0] * (n + 1) for _ in range(n)]
        for i, v in enumerate(grid):
            row_count[i // n][v] += 1
            col_count[i % n][v] += 1
        return [i for b in self.swappable for i in self.free[b]
                if row_count[i // n][grid[i]] > 1 or col_count[i % n][grid[i]] > 1]

    def improve(self, grid):
        """Local search on one grid (changes it in place and returns it)."""
        n, rows, cols = self.p.n, self.p.rows, self.p.cols
        for _ in range(self.params.ls_steps):
            conflicted = self.conflicted_cells(grid)
            if not conflicted:
                break                                      # no clash left
            i = self.rng.choice(conflicted)
            best_change, best_j = None, None
            for j in self.free[self.p.box_of(i)]:
                if j == i:
                    continue
                # only the rows and columns of cells i and j can change
                units = [rows[i // n], cols[i % n]]
                if j // n != i // n:
                    units.append(rows[j // n])
                if j % n != i % n:
                    units.append(cols[j % n])
                before = self.missing_in(grid, units)
                grid[i], grid[j] = grid[j], grid[i]        # try the swap
                change = self.missing_in(grid, units) - before
                grid[i], grid[j] = grid[j], grid[i]        # undo it
                better = best_change is None or change < best_change
                tie = change == best_change and self.rng.random() < 0.5      # equal: choose at random
                if better or tie:
                    best_change, best_j = change, j
            if best_j is None or best_change > 0:
                break                                      # every swap would make it worse
            grid[i], grid[best_j] = grid[best_j], grid[i]  # keep the best swap
        return grid
