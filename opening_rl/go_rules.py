"""Rules and platform state. Python 3.7, standard library only."""
import json
from collections import namedtuple

PASS = -1
BLACK, WHITE = 1, 2
ORDER = (12, 7, 11, 13, 17, 6, 8, 16, 18, 2, 10, 22, 14,
         1, 5, 3, 15, 21, 9, 23, 19, 0, 4, 20, 24)
State = namedtuple("State", "board previous turn ply passes")
NEIGHBORS = tuple(tuple(r * 5 + c
                  for r, c in ((p // 5 - 1, p % 5), (p // 5 + 1, p % 5),
                               (p // 5, p % 5 - 1), (p // 5, p % 5 + 1))
                  if 0 <= r < 5 and 0 <= c < 5) for p in range(25))


def initial():
    return State((0,) * 25, (0,) * 25, 1, 0, 0)


def group(board, start):
    stones, air, stack = {start}, set(), [start]
    while stack:
        p = stack.pop()
        for q in NEIGHBORS[p]:
            if board[q] == 0:
                air.add(q)
            elif board[q] == board[start] and q not in stones:
                stones.add(q)
                stack.append(q)
    return stones, air


def play_board(board, previous, point, color):
    if point == PASS:
        return board
    if not 0 <= point < 25 or board[point] != 0:
        return None
    result, checked, dead = list(board), set(), set()
    result[point] = color
    for q in NEIGHBORS[point]:
        if result[q] == 3 - color and q not in checked:
            stones, air = group(result, q)
            checked.update(stones)
            if not air:
                dead.update(stones)
    for q in dead:
        result[q] = 0
    if not group(result, point)[1]:
        return None
    result = tuple(result)
    return None if result == previous else result


def terminal(state):
    return state.passes >= 2 or state.ply >= 24


def advance(state, point):
    board = play_board(state.board, state.previous, point, state.turn)
    if board is None:
        raise ValueError("Illegal move: " + str(point))
    return State(board, state.board, 3 - state.turn, state.ply + 1,
                 state.passes + 1 if point == PASS else 0)


def margin(state, color):
    value = state.board.count(1) - state.board.count(2) - 2.5
    return value if color == 1 else -value


def read_input():
    with open("input.txt", "r") as stream:
        lines = [line.strip() for line in stream if line.strip()]
    if len(lines) != 11 or lines[0] not in ("1", "2"):
        raise ValueError("Invalid input.txt")
    if any(len(row) != 5 or any(c not in "012" for c in row) for row in lines[1:]):
        raise ValueError("Invalid board")
    return (int(lines[0]), tuple(int(c) for row in lines[1:6] for c in row),
            tuple(int(c) for row in lines[6:11] for c in row))


def opening_key(color, previous, board):
    # Only recognize genuine initial boards. No history file needed.
    if color == BLACK and not any(previous) and not any(board):
        return "black_start"
    if (color == WHITE and not any(previous) and board.count(BLACK) == 1
            and board.count(WHITE) == 0):
        return "white_after_{}".format(board.index(BLACK))
    return None
