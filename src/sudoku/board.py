"""
The Sudoku board: reading a puzzle, the rules, and checking a solution.

A puzzle is stored as a flat list of N*N numbers, row by row. 0 means an empty cell.
Supported sizes (the box shape is rows x columns of one box):
    4x4 -> 2x2 boxes,   6x6 -> 2x3 boxes,   9x9 -> 3x3 boxes
"""

BOX_SHAPES = {4: (2, 2), 6: (2, 3), 9: (3, 3)}


class PuzzleError(ValueError):
    """Raised when the input is not a valid puzzle; the message says what is wrong."""


class Puzzle:
    """One Sudoku puzzle: its size, its box shape, its cells and the groups of cells (units)."""

    def __init__(self, cells, name=""):
        """Build a puzzle from a flat list of numbers (0 = empty) and check that it is valid."""
        self.cells = list(cells)
        self.name = name
        size = round(len(self.cells) ** 0.5)
        if size * size != len(self.cells) or size not in BOX_SHAPES:
            raise PuzzleError(f"{len(self.cells)} cells do not make a 4x4, 6x6 or 9x9 grid "
                              f"(need 16, 36 or 81 cells).")
        self.n = size
        self.box_rows, self.box_cols = BOX_SHAPES[size]
        for i, value in enumerate(self.cells):
            if not 0 <= value <= size:
                raise PuzzleError(f"Cell r{i // size + 1}c{i % size + 1} holds {value}; "
                                  f"a {size}x{size} puzzle only allows 1 to {size}.")

        # rows, columns and boxes, each a list of cell indexes
        n, br, bc = self.n, self.box_rows, self.box_cols
        self.rows = [[r * n + c for c in range(n)] for r in range(n)]
        self.cols = [[r * n + c for r in range(n)] for c in range(n)]
        self.boxes = []
        for top in range(0, n, br):
            for left in range(0, n, bc):
                self.boxes.append([(top + r) * n + (left + c) for r in range(br) for c in range(bc)])

        # peers of a cell = every other cell in its row, column or box
        self.peers = []
        for i in range(n * n):
            group = set(self.rows[i // n]) | set(self.cols[i % n]) | set(self.boxes[self.box_of(i)])
            group.discard(i)
            self.peers.append(sorted(group))

        clash = first_clash(self, self.cells)
        if clash:
            raise PuzzleError(clash)

    def box_of(self, i):
        """Index of the box that contains cell i."""
        r, c = divmod(i, self.n)
        return (r // self.box_rows) * (self.n // self.box_cols) + c // self.box_cols

    def text(self):
        """The puzzle as one line of digits, '.' for empty cells."""
        return "".join(str(v) if v else "." for v in self.cells)


def parse(text, name=""):
    """Read a puzzle from text.

    Accepted: digits 1-9 for clues and '.' or '0' for empty cells, on one line or one row per line.
    Spaces, '|' and '-' (often used to draw boxes) are ignored.
    """
    cells = []
    for ch in text:
        if ch in " \t\r\n|-+":
            continue
        if ch == ".":
            cells.append(0)
        elif ch.isdigit():
            cells.append(int(ch))
        else:
            raise PuzzleError(f"Unexpected character '{ch}'. Use digits for clues and '.' or 0 for empty cells.")
    if not cells:
        raise PuzzleError("The puzzle is empty.")
    return Puzzle(cells, name)


def first_clash(puzzle, grid):
    """Return a message about the first repeated digit in a row, column or box, or '' if there is none."""
    n = puzzle.n
    for kind, units in (("row", puzzle.rows), ("column", puzzle.cols), ("box", puzzle.boxes)):
        for k, unit in enumerate(units):
            seen = {}
            for i in unit:
                v = grid[i]
                if v and v in seen:
                    j = seen[v]
                    return (f"Digit {v} appears twice in {kind} {k + 1} "
                            f"(cells r{j // n + 1}c{j % n + 1} and r{i // n + 1}c{i % n + 1}).")
                seen[v] = i
    return ""


def check_solution(puzzle, grid):
    """Return '' if grid is a correct solution of puzzle, otherwise the reason it is not."""
    if grid is None or len(grid) != len(puzzle.cells):
        return "No complete grid."
    if any(v < 1 or v > puzzle.n for v in grid):
        return "The grid still has empty or invalid cells."
    for i, clue in enumerate(puzzle.cells):
        if clue and grid[i] != clue:
            return f"The clue in r{i // puzzle.n + 1}c{i % puzzle.n + 1} was changed."
    return first_clash(puzzle, grid)


def count_clashes(puzzle, grid):
    """The cost used by the GA and MA (Equation 2 in the report).

    For every row and every column, count how many digits are missing (N minus the number of
    different digits). A correct solution has cost 0. Boxes are not counted because the GA and MA
    always keep every box correct.
    """
    n = puzzle.n
    missing = 0
    for unit in puzzle.rows + puzzle.cols:
        missing += n - len({grid[i] for i in unit})
    return missing


def show(puzzle, grid):
    """The grid as text with lines between the boxes (for the GUI and for exported solutions)."""
    n, br, bc = puzzle.n, puzzle.box_rows, puzzle.box_cols
    lines = []
    for r in range(n):
        if r and r % br == 0:
            lines.append("-" * (2 * n + 2 * (n // bc - 1) - 1))
        row = []
        for c in range(n):
            if c and c % bc == 0:
                row.append("|")
            v = grid[r * n + c]
            row.append(str(v) if v else ".")
        lines.append(" ".join(row))
    return "\n".join(lines)
