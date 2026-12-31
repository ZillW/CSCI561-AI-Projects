"""Deployment: learned opening action; original multi-step search otherwise."""
import json
import os
import sys
import go_rules as go
import opening_book as ob
from search_core import OriginalSearch

CPU_SECONDS = 2.0
WALL_SECONDS = 3.0


def main():
    color, previous, board = go.read_input()
    state = go.State(board, previous, color, 0, 0)
    # Search intentionally uses original semantics, so no invented ply estimate
    # or progress file is needed. The external host controls the real terminal.
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opening_book.json")
    if os.path.exists(path):
        book = ob.load(path)
        move = ob.select(book, color, previous, board)
    else:
        move = None
    search = None
    if move is None:
        search = OriginalSearch(color, CPU_SECONDS, WALL_SECONDS)
        move = search.choose(state)
    if go.play_board(board, previous, move, color) is None:
        raise ValueError("Invalid selected action")
    with open("output.txt", "w", newline="\n") as stream:
        stream.write("PASS\n" if move == go.PASS else "{},{}\n".format(*divmod(move, 5)))
    if os.environ.get("GO_DEBUG") == "1":
        print("source={} depth={} move={}".format("book" if search is None else "original_search",
              0 if search is None else search.completed_depth, move), file=sys.stderr)


if __name__ == "__main__":
    main()
