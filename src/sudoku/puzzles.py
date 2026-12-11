"""Loading the test set (data/instances.json) used by the GUI and the experiments."""
import json
import os

from .board import parse

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")


def load_test_set():
    """All test puzzles as (information dict, Puzzle) pairs, in the order of the file."""
    with open(os.path.join(DATA, "instances.json"), encoding="utf-8") as f:
        items = json.load(f)
    return [(item, parse(item["text"], item["name"])) for item in items]
