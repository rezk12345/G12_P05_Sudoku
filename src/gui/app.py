"""
Streamlit GUI for the Sudoku solver (start it with:  python src/main.py).

Sidebar: choose the grid size and the puzzle (from the test set, or typed in).
Tabs:
  Solve               choose an algorithm, watch it work, see the solution and its numbers
  Compare             run all three algorithms on the same puzzle, side by side
  Results and export  every run of this session in one table; download it as CSV
"""
import os
import sys
import time

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sudoku.backtracking import count_solutions          # noqa: E402
from sudoku.board import PuzzleError, parse               # noqa: E402
from sudoku.puzzles import load_test_set                  # noqa: E402
from sudoku.runner import ALGORITHMS, TIME_LIMITS, run    # noqa: E402

SIZES = {"4×4 (2×2 boxes)": 4, "6×6 (2×3 boxes)": 6, "9×9 (3×3 boxes)": 9}


# ---------------------------------------------------------------- drawing the board
def clash_cells(puzzle, grid):
    """Cells whose digit is repeated in their row, column or box (drawn in red)."""
    bad = set()
    for unit in puzzle.rows + puzzle.cols + puzzle.boxes:
        seen = {}
        for i in unit:
            v = grid[i]
            if v:
                if v in seen:
                    bad.update((i, seen[v]))
                seen[v] = i
    return bad


def board_html(puzzle, grid, cell_px=34):
    """The grid as an HTML table: clues in black, digits placed by the algorithm in blue, clashes in red."""
    n, br, bc = puzzle.n, puzzle.box_rows, puzzle.box_cols
    bad = clash_cells(puzzle, grid)
    rows = []
    for r in range(n):
        tds = []
        for c in range(n):
            i = r * n + c
            v = grid[i]
            style = [f"width:{cell_px}px;height:{cell_px}px;text-align:center;font-size:{cell_px // 2}px;"
                     "border:1px solid #bbb;"]
            if c % bc == 0:
                style.append("border-left:2px solid #222;")
            if r % br == 0:
                style.append("border-top:2px solid #222;")
            if c == n - 1:
                style.append("border-right:2px solid #222;")
            if r == n - 1:
                style.append("border-bottom:2px solid #222;")
            if puzzle.cells[i]:
                style.append("font-weight:bold;color:#191919;background:#eee;")
            else:
                style.append("color:#257de0;")
            if i in bad:
                style.append("background:#fdd;color:#c00;")
            tds.append(f'<td style="{"".join(style)}">{v if v else ""}</td>')
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return '<table style="border-collapse:collapse;margin:4px 0">' + "".join(rows) + "</table>"


def remember(result):
    """Add a run to the session's results table (Results and export tab)."""
    st.session_state.setdefault("log", []).append(result.row())


# ---------------------------------------------------------------- page and sidebar
st.set_page_config(page_title="Sudoku solver", layout="wide")
st.markdown("### Sudoku solver: backtracking, genetic algorithm and memetic algorithm")

with st.sidebar:
    st.header("1. Puzzle")
    size = SIZES[st.selectbox("Grid size", list(SIZES), index=2)]
    source = st.radio("Where does the puzzle come from?", ["Test set", "Type my own"])
    puzzle, error = None, None
    if source == "Test set":
        choices = {item["name"]: p for item, p in load_test_set() if item["size"] == size}
        name = st.selectbox("Puzzle", list(choices))
        puzzle = choices[name]
    else:
        text = st.text_area(f"Type the {size}×{size} puzzle: one row per line, '.' or 0 for empty cells",
                            height=200, placeholder="1.3.\n..2.\n.3..\n...4" if size == 4 else "")
        if text.strip():
            try:
                puzzle = parse(text, name=f"typed {size}x{size}")
                if puzzle.n != size:
                    error = f"You typed a {puzzle.n}×{puzzle.n} puzzle but chose {size}×{size}."
                    puzzle = None
            except PuzzleError as e:
                error = str(e)
    if error:
        st.error(error)
    elif puzzle is not None:
        st.caption(f"{sum(1 for v in puzzle.cells if v)} clues, {puzzle.cells.count(0)} empty cells. "
                   f"Time limit: {TIME_LIMITS[size]:.0f} s per run.")

if puzzle is None:
    st.info("Choose or type a puzzle in the sidebar to start.")
    st.stop()

tab_solve, tab_compare, tab_results = st.tabs(["Solve", "Compare", "Results and export"])

# ---------------------------------------------------------------- Solve
with tab_solve:
    algorithm = st.radio("2. Algorithm", ALGORITHMS, horizontal=True)
    left, right = st.columns([1, 1])
    board_spot = left.empty()
    board_spot.markdown(board_html(puzzle, puzzle.cells), unsafe_allow_html=True)
    status = right.empty()
    chart_spot = right.empty()
    if st.button(f"Solve with {algorithm}", type="primary"):
        history = []
        last_draw = [0.0]

        def show_progress(grid, info):
            """Draw the board while the algorithm works (every step for backtracking, ~10 times/s for GA/MA)."""
            if "generation" in info:
                history.append({"best clashes": info["best clashes"], "mean clashes": info["mean clashes"]})
                if time.perf_counter() - last_draw[0] < 0.1:
                    return
                chart_spot.line_chart(pd.DataFrame(history))
            last_draw[0] = time.perf_counter()
            board_spot.markdown(board_html(puzzle, grid), unsafe_allow_html=True)
            status.write("  \n".join(f"**{k}:** {v}" for k, v in info.items()))

        result = run(algorithm, puzzle, seed=len(st.session_state.get("log", [])), on_progress=show_progress)
        remember(result)
        board_spot.markdown(board_html(puzzle, result.grid or puzzle.cells), unsafe_allow_html=True)
        if history:
            chart_spot.line_chart(pd.DataFrame(history))
        if result.correct:
            message = ("Solved and checked: every row, column and box holds each digit once, "
                       "and no clue was changed.")
            if algorithm == "Backtracking":
                try:
                    unique = count_solutions(puzzle, limit=2, time_limit=TIME_LIMITS[size]) == 1
                    message += (" The solution is unique (the search found no second solution)." if unique
                                else " WARNING: this puzzle has more than one solution.")
                except TimeoutError:
                    message += " Uniqueness could not be checked within the time limit."
            status.success(message)
        else:
            status.error(f"Not solved within {TIME_LIMITS[size]:.0f} s. The best grid found is shown; "
                         f"red cells clash ({result.clashes} clashes left).")
        a, b, c = right.columns(3)
        a.metric("Time", f"{result.time_ms:,.1f} ms")
        b.metric(result.unit.capitalize(), f"{result.iterations:,}")
        c.metric("Clashes left", result.clashes)
        right.caption("The time here includes drawing the board; the Compare tab measures without drawing.")
        right.download_button("Download this solution (.txt)", result.text(),
                              file_name=f"{puzzle.name.replace(' ', '_')}_{algorithm.split()[0]}.txt")

# ---------------------------------------------------------------- Compare
with tab_compare:
    st.write("Runs the three algorithms on the same puzzle with the same time limit, without drawing.")
    if st.button("Compare all three", type="primary"):
        results = []
        columns = st.columns(3)
        for col, algorithm in zip(columns, ALGORITHMS):
            with col:
                st.markdown(f"**{algorithm}**")
                with st.spinner("running..."):
                    result = run(algorithm, puzzle, seed=len(st.session_state.get("log", [])))
                remember(result)
                results.append(result)
                st.markdown(board_html(puzzle, result.grid or puzzle.cells, cell_px=26), unsafe_allow_html=True)
                st.write("Solved" if result.correct else f"Not solved ({result.clashes} clashes left)")
        table = pd.DataFrame([{"Algorithm": r.algorithm, "Solved": "yes" if r.correct else "no",
                               "Time (ms)": round(r.time_ms, 2), "Iterations": r.iterations,
                               "Iteration unit": r.unit, "Clashes left": r.clashes} for r in results])
        st.dataframe(table, hide_index=True)

# ---------------------------------------------------------------- Results and export
with tab_results:
    log = st.session_state.get("log", [])
    if not log:
        st.info("No runs yet. Every run from the Solve and Compare tabs appears here.")
    else:
        df = pd.DataFrame(log)
        st.dataframe(df.drop(columns=["solution"]), hide_index=True)
        st.download_button("Download all results (.csv)", df.to_csv(index=False), file_name="sudoku_results.csv")
        if st.button("Clear the table"):
            st.session_state["log"] = []
            st.rerun()
