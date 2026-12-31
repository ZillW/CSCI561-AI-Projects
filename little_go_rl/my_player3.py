"""5x5 Little-Go: standard library only, compatible with Python 3.7.

This tutorial learns afterstate values by episodic Monte Carlo control.
Local training imports this module; Vocareum runs its main() once per move.
"""
import json
import math
import os
import random
from collections import namedtuple

PASS = -1
EMPTY, BLACK, WHITE = 0, 1, 2
MAX_PLIES = 24
KOMI = 2.5
MODEL_VERSION = 1
# Keep 1 for the first experiment: training and deployment use the same policy.
# Optional 3-ply alpha-beta is available, but must be evaluated separately.
PLAY_DEPTH = 1
State = namedtuple("State", "board previous turn ply passes")
ORDER = (12, 7, 11, 13, 17, 6, 8, 16, 18, 2, 10, 22, 14,
         1, 5, 3, 15, 21, 9, 23, 19, 0, 4, 20, 24)
NEIGHBORS = tuple(tuple(rr * 5 + cc
                  for rr, cc in ((p // 5 - 1, p % 5), (p // 5 + 1, p % 5),
                                 (p // 5, p % 5 - 1), (p // 5, p % 5 + 1))
                  if 0 <= rr < 5 and 0 <= cc < 5) for p in range(25))
FEATURE_NAMES = ["bias", "stone_margin", "my_liberties", "opponent_liberties",
                 "my_atari", "opponent_atari", "my_two_liberties",
                 "opponent_two_liberties", "center_difference",
                 "phase", "late_stone_margin"]


def initial_state():
    empty = (0,) * 25
    return State(empty, empty, BLACK, 0, 0)


def group_liberties(board, start):
    if board[start] == EMPTY:
        return set(), set()
    group, air, stack = {start}, set(), [start]
    while stack:
        p = stack.pop()
        for q in NEIGHBORS[p]:
            if board[q] == EMPTY:
                air.add(q)
            elif board[q] == board[start] and q not in group:
                group.add(q)
                stack.append(q)
    return group, air


def move_board(board, previous, move, color):
    if move == PASS:
        return board
    if not 0 <= move < 25 or board[move] != EMPTY:
        return None
    result = list(board)
    result[move] = color
    seen, dead = set(), set()
    for q in NEIGHBORS[move]:
        if result[q] == 3 - color and q not in seen:
            group, air = group_liberties(result, q)
            seen.update(group)
            if not air:
                dead.update(group)
    for q in dead:
        result[q] = EMPTY
    if not group_liberties(result, move)[1]:
        return None
    result = tuple(result)
    if result == previous:
        return None
    return result


def is_terminal(state):
    return state.passes >= 2 or (state.ply is not None and state.ply >= MAX_PLIES)


def advance(state, move, board=None):
    if is_terminal(state):
        raise ValueError("Cannot play after terminal state")
    if board is None:
        board = move_board(state.board, state.previous, move, state.turn)
    if board is None:
        raise ValueError("Illegal move")
    return State(board, state.board, 3 - state.turn,
                 None if state.ply is None else state.ply + 1,
                 state.passes + 1 if move == PASS else 0)


def legal_children(state):
    if is_terminal(state):
        return []
    result = []
    for move in ORDER:
        if state.board[move] != EMPTY:
            continue
        board = move_board(state.board, state.previous, move, state.turn)
        if board is not None:
            result.append((move, advance(state, move, board)))
    result.append((PASS, advance(state, PASS, state.board)))
    return result


def margin(state, color):
    black = state.board.count(BLACK) - state.board.count(WHITE) - KOMI
    return black if color == BLACK else -black


def outcome(state, color):
    score = margin(state, color)
    return 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)


def features(state, color):
    # A deliberately small, lossy representation: it does not uniquely encode
    # the entire game state. Exact legality is always checked with State.
    liberties = [0, 0, 0]
    atari = [0, 0, 0]
    two = [0, 0, 0]
    centers = [0, 0, 0]
    visited = set()
    for p, stone in enumerate(state.board):
        if stone == EMPTY or p in visited:
            continue
        group, air = group_liberties(state.board, p)
        visited.update(group)
        liberties[stone] += min(len(air), 6)
        if len(air) == 1:
            atari[stone] += len(group)
        elif len(air) == 2:
            two[stone] += len(group)
        centers[stone] += sum(4 - abs(q // 5 - 2) - abs(q % 5 - 2)
                              for q in group)
    other = 3 - color
    phase = state.ply / 24.0 if state.ply is not None else 0.5
    diff = margin(state, color) / 25.0
    return [1.0, diff, liberties[color] / 100.0, liberties[other] / 100.0,
            atari[color] / 25.0, atari[other] / 25.0,
            two[color] / 25.0, two[other] / 25.0,
            (centers[color] - centers[other]) / 100.0,
            phase, phase * diff]


def new_model():
    # Hand-set initialization, NOT trained weights and NOT a promised strong AI.
    weights = [0.0, 1.5, 0.20, -0.20, -0.60, 0.60,
               -0.10, 0.10, 0.08, 0.0, 0.30]
    return {"version": MODEL_VERSION, "feature_names": FEATURE_NAMES[:],
            "black": weights[:], "white": weights[:], "episodes": 0}


def weights_for(model, color):
    return model["black" if color == BLACK else "white"]


def prediction(model, state, color):
    x = features(state, color)
    return math.tanh(sum(w * v for w, v in zip(weights_for(model, color), x)))


def save_model(path, model):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w") as stream:
        json.dump(model, stream, indent=2)
    os.replace(temporary, path)


def load_model(path):
    with open(path, "r") as stream:
        model = json.load(stream)
    if (model.get("version") != MODEL_VERSION or
            model.get("feature_names") != FEATURE_NAMES):
        raise ValueError("Incompatible model format")
    for color in (BLACK, WHITE):
        weights = weights_for(model, color)
        if len(weights) != len(FEATURE_NAMES) or not all(
                isinstance(w, (int, float)) and math.isfinite(w) for w in weights):
            raise ValueError("Invalid model weights")
    if type(model.get("episodes")) is not int or model["episodes"] < 0:
        raise ValueError("Invalid episode count")
    return model


def terminal_search_value(state, color):
    return outcome(state, color) * 10.0 + margin(state, color) / 100.0


def search_value(state, model, color, depth, alpha, beta):
    if is_terminal(state):
        return terminal_search_value(state, color)
    if depth == 0:
        return prediction(model, state, color)
    maximizing = state.turn == color
    best = -float("inf") if maximizing else float("inf")
    for _, child in legal_children(state):
        value = search_value(child, model, color, depth - 1, alpha, beta)
        if maximizing:
            best = max(best, value)
            alpha = max(alpha, best)
        else:
            best = min(best, value)
            beta = min(beta, best)
        if beta <= alpha:
            break
    return best


def choose(state, model, rng, epsilon=0.0, depth=1):
    if depth not in (1, 3):
        raise ValueError("Use depth 1 or 3 so normal leaves follow our own move")
    children = legal_children(state)
    if not children:
        raise ValueError("Cannot choose in a terminal state")
    if rng.random() < epsilon:
        return rng.choice(children)
    best, candidates = -float("inf"), []
    for move, child in children:
        value = search_value(child, model, state.turn, depth - 1,
                             -float("inf"), float("inf"))
        if value > best + 1e-10:
            best, candidates = value, [(move, child)]
        elif abs(value - best) <= 1e-10:
            candidates.append((move, child))
    return rng.choice(candidates)


def read_platform_input():
    with open("input.txt", "r") as stream:
        lines = [line.strip() for line in stream if line.strip()]
    if len(lines) != 11 or lines[0] not in ("1", "2"):
        raise ValueError("Bad input.txt")
    if any(len(line) != 5 or any(c not in "012" for c in line)
           for line in lines[1:]):
        raise ValueError("Bad board row")
    previous = tuple(int(c) for row in lines[1:6] for c in row)
    board = tuple(int(c) for row in lines[6:11] for c in row)
    return int(lines[0]), previous, board


def platform_state(color, previous, board):
    empty = (0,) * 25
    if color == BLACK and previous == board == empty:
        return State(board, previous, color, 0, 0)
    if (color == WHITE and previous == empty and board.count(WHITE) == 0
            and board.count(BLACK) <= 1):
        return State(board, previous, color, 1, int(board == previous))
    opponent_pass = int(board == previous)
    try:
        with open("rl_progress.json", "r") as stream:
            saved = json.load(stream)
        ply, old_passes = saved["ply"], saved["passes"]
        if (saved["color"] != color or tuple(saved["after"]) != previous or
                type(ply) is not int or not 0 < ply < MAX_PLIES or
                type(old_passes) is not int or old_passes not in (0, 1)):
            raise ValueError("History mismatch")
        if board != previous:
            changed = [p for p in range(25)
                       if previous[p] == EMPTY and board[p] == 3 - color]
            if (len(changed) != 1 or move_board(previous, tuple(saved["before"]),
                                               changed[0], 3 - color) != board):
                raise ValueError("Opponent transition mismatch")
        return State(board, previous, color, ply + 1,
                     old_passes + 1 if opponent_pass else 0)
    except (OSError, ValueError, KeyError, TypeError):
        # No fabricated end-of-game step count when history is unavailable.
        return State(board, previous, color, None, opponent_pass)


def main():
    color, previous, board = read_platform_input()
    state = platform_state(color, previous, board)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json")
    model = load_model(model_path)
    if is_terminal(state):
        move, child = PASS, state
    else:
        move, child = choose(state, model, random.Random(), depth=PLAY_DEPTH)
    with open("output.txt", "w", newline="\n") as stream:
        stream.write("PASS\n" if move == PASS else "{},{}\n".format(*divmod(move, 5)))
    try:
        with open("rl_progress.json", "w") as stream:
            json.dump({"color": color, "before": list(board),
                       "after": list(child.board), "ply": child.ply,
                       "passes": child.passes}, stream)
    except OSError:
        pass


if __name__ == "__main__":
    main()
