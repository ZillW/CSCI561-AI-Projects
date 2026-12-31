"""Opening-only episodic Monte Carlo action-value learning."""
import json
import math
import os
import go_rules as go

VERSION = 1


def scenario_state(key):
    if key == "black_start":
        return go.initial()
    if not key.startswith("white_after_"):
        raise ValueError("Unknown scenario")
    point = int(key.split("_")[-1])
    return go.advance(go.initial(), point)


def default_action(key):
    if key == "black_start":
        return 12
    return 11 if key == "white_after_12" else 12


def new_book(depths, rollout_depth):
    return {"version": VERSION, "method": "opening_monte_carlo_control",
            "depths": depths, "rollout_depth": rollout_depth,
            "episodes": 0, "statistics": {}, "policy": {}, "validation": []}


def load(path):
    with open(path, "r") as stream:
        book = json.load(stream)
    if book.get("version") != VERSION or book.get("method") != "opening_monte_carlo_control":
        raise ValueError("Incompatible opening book")
    for key, point in book["policy"].items():
        state = scenario_state(key)
        if type(point) is not int or go.play_board(state.board, state.previous, point, state.turn) is None:
            raise ValueError("Illegal action in opening book")
    return book


def save(path, book):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as stream:
        json.dump(book, stream, indent=2)
    os.replace(path + ".tmp", path)


def observe(book, key, point, opponent_depth, final_margin):
    entries = book["statistics"].setdefault(key, {}).setdefault(str(point), {})
    stats = entries.setdefault(str(opponent_depth), {"n": 0, "wins": 0, "margin": 0.0})
    stats["n"] += 1
    stats["wins"] += int(final_margin > 0)
    stats["margin"] += final_margin
    book["episodes"] += 1


def action_value(book, key, point):
    stats = book["statistics"].get(key, {}).get(str(point), {})
    required = [str(d) for d in book["depths"]]
    if any(d not in stats or stats[d]["n"] == 0 for d in required):
        return None
    win_rate = sum(stats[d]["wins"] / stats[d]["n"] for d in required) / len(required)
    mean_margin = sum(stats[d]["margin"] / stats[d]["n"] for d in required) / len(required)
    # Return components separately: winning is primary, margin only breaks ties.
    return win_rate, mean_margin


def update_policy(book):
    # Conservative deployment gate: activate a new action only if it wins
    # against more training opponent policies than the ORIGINAL opening.
    # More margin alone is not enough to disturb a working opening.
    book["policy"] = {}
    book["decisions"] = {}
    for key, entries in book["statistics"].items():
        fallback = default_action(key)
        ranked = []
        for action in entries:
            point = int(action)
            value = action_value(book, key, point)
            if value is not None:
                ranked.append((value, point == fallback, -go.ORDER.index(point), point))
        if ranked:
            selected = max(ranked)[-1]
            best_value = action_value(book, key, selected)
            original_value = action_value(book, key, fallback)
            activated = original_value is not None and best_value[0] > original_value[0]
            if activated:
                book["policy"][key] = selected
            book["decisions"][key] = {
                "candidate": selected, "original": fallback,
                "candidate_value": list(best_value),
                "original_value": None if original_value is None else list(original_value),
                "activated": activated}


def select(book, color, previous, board):
    key = go.opening_key(color, previous, board)
    if key is None:
        return None
    point = book.get("policy", {}).get(key)
    if point is None or go.play_board(board, previous, point, color) is None:
        return None
    return point
