"""
Genetic algorithm (GA) for Sudoku (Section 3.2 of the report).

Representation: a full grid in which every box already holds each digit once. Only the empty cells
of a box are filled, with the box's missing digits in random order, so
  * the clues are never changed (the Phase 1 feedback), and
  * every box is always correct; only rows and columns can clash.
Cost: count_clashes (missing digits in rows and columns); 0 means solved.

One generation:
  1. keep the `elite` best grids unchanged (elitism);
  2. make the other children: pick two parents by tournament, cross them over, mutate;
  3. improve each child (does nothing in the GA; the memetic algorithm adds local search here).
If the best cost has not improved for `restart_after` generations, the whole population is replaced
by new random grids (a restart). The best grid ever found is remembered.
The run stops when a grid has cost 0 or when the time limit is reached.
"""
import random
import time

from .board import count_clashes


class GAParams:
    """GA settings. The defaults are the tuned values (Section 4.3)."""

    def __init__(self, population=150, elite=2, tournament=3, crossover_rate=0.8, mutation_rate=0.9,
                 restart_after=100, time_limit=60.0):
        """Store the settings (see the comment on each one)."""
        self.population = population          # grids per generation
        self.elite = elite                    # best grids copied unchanged to the next generation
        self.tournament = tournament          # grids compared in each tournament
        self.crossover_rate = crossover_rate  # chance that two parents are crossed (else copy parent 1)
        self.mutation_rate = mutation_rate    # chance that a child gets one swap
        self.restart_after = restart_after    # generations without progress before a restart
        self.time_limit = time_limit          # seconds


class GAResult:
    """What one GA or MA run returns."""

    def __init__(self):
        """Start with an empty result; solve() fills it in."""
        self.solved = False
        self.grid = None            # best grid found
        self.best_cost = None       # its clashes (0 = solved)
        self.generations = 0        # the iteration count
        self.evaluations = 0        # grids whose cost was computed
        self.restarts = 0
        self.time_s = 0.0
        self.timed_out = False
        self.history = []           # best cost of each generation (for the progress chart)


class GeneticAlgorithm:
    """The GA. The memetic algorithm (memetic.py) is the same class with improve() replaced."""

    name = "Genetic algorithm"

    def __init__(self, puzzle, params=None, seed=None, on_generation=None):
        """
        puzzle         the Puzzle to solve
        params         GAParams (tuned defaults if None)
        seed           random seed, so that a run can be repeated exactly
        on_generation  optional function(generation, best_grid, best_cost, mean_cost) for the GUI
        """
        self.p = puzzle
        self.params = params or self.default_params()
        self.rng = random.Random(seed)
        self.on_generation = on_generation
        # for every box: its empty cells and the digits missing from it
        self.free = []
        self.missing = []
        for box in puzzle.boxes:
            empty = [i for i in box if puzzle.cells[i] == 0]
            used = {puzzle.cells[i] for i in box}
            self.free.append(empty)
            self.missing.append([d for d in range(1, puzzle.n + 1) if d not in used])
        # boxes where a swap is possible (at least two empty cells)
        self.swappable = [b for b in range(puzzle.n) if len(self.free[b]) >= 2]

    def default_params(self):
        """Tuned settings for this algorithm."""
        return GAParams()

    # ------------------------------------------------------------------ building blocks
    def random_grid(self):
        """A new grid: the clues, plus each box's missing digits in random order."""
        grid = list(self.p.cells)
        for cells, digits in zip(self.free, self.missing):
            shuffled = digits[:]
            self.rng.shuffle(shuffled)
            for i, d in zip(cells, shuffled):
                grid[i] = d
        return grid

    def cost(self, grid):
        """Clashes in rows and columns (0 = solved)."""
        self.result.evaluations += 1
        return count_clashes(self.p, grid)

    def tournament(self, population, costs):
        """Pick `tournament` grids at random and return the one with the lowest cost."""
        picks = [self.rng.randrange(len(population)) for _ in range(self.params.tournament)]
        best = min(picks, key=lambda k: costs[k])
        return population[best]

    def crossover(self, a, b):
        """Box crossover: the child takes each box from parent a or parent b (50% each).

        Whole boxes are copied, so every box of the child is still correct and no clue changes.
        """
        child = list(a)
        if self.rng.random() < self.params.crossover_rate:
            for cells in self.free:
                if self.rng.random() < 0.5:
                    for i in cells:
                        child[i] = b[i]
        return child

    def mutate(self, grid):
        """Swap mutation: swap two empty cells of one random box (the box stays correct)."""
        if self.swappable and self.rng.random() < self.params.mutation_rate:
            cells = self.free[self.rng.choice(self.swappable)]
            i, j = self.rng.sample(cells, 2)
            grid[i], grid[j] = grid[j], grid[i]

    def improve(self, grid):
        """The GA does not improve children. The memetic algorithm replaces this with local search."""
        return grid

    # ------------------------------------------------------------------ main loop
    def solve(self):
        """Run until a solution is found or the time limit is reached; return a GAResult."""
        prm, res = self.params, GAResult()
        self.result = res
        start = time.perf_counter()

        population = [self.improve(self.random_grid()) for _ in range(prm.population)]
        costs = [self.cost(g) for g in population]
        best_k = min(range(prm.population), key=lambda k: costs[k])
        res.grid, res.best_cost = list(population[best_k]), costs[best_k]
        no_progress = 0

        while res.best_cost > 0:
            if time.perf_counter() - start > prm.time_limit:
                res.timed_out = True
                break
            res.generations += 1

            # 1. elitism: the best grids go to the next generation unchanged
            order = sorted(range(prm.population), key=lambda k: costs[k])
            new_population = [population[k] for k in order[:prm.elite]]
            # 2-3. children: tournament, crossover, mutation, (local search in the MA)
            while len(new_population) < prm.population:
                mother = self.tournament(population, costs)
                father = self.tournament(population, costs)
                child = self.crossover(mother, father)
                self.mutate(child)
                new_population.append(self.improve(child))
            population = new_population
            costs = [self.cost(g) for g in population]

            # remember the best grid ever found
            best_k = min(range(prm.population), key=lambda k: costs[k])
            if costs[best_k] < res.best_cost:
                res.grid, res.best_cost = list(population[best_k]), costs[best_k]
                no_progress = 0
            else:
                no_progress += 1
            res.history.append(res.best_cost)
            if self.on_generation:
                self.on_generation(res.generations, res.grid, res.best_cost, sum(costs) / len(costs))

            # restart: replace the whole population when the search is stuck
            if no_progress >= prm.restart_after and res.best_cost > 0:
                population = [self.improve(self.random_grid()) for _ in range(prm.population)]
                costs = [self.cost(g) for g in population]
                res.restarts += 1
                no_progress = 0
                best_k = min(range(prm.population), key=lambda k: costs[k])
                if costs[best_k] < res.best_cost:
                    res.grid, res.best_cost = list(population[best_k]), costs[best_k]

        res.solved = res.best_cost == 0
        res.time_s = time.perf_counter() - start
        return res
