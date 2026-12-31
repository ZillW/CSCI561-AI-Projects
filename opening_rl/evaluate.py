"""One game per distinct scenario/depth/protocol; no fake 100-game repeats."""
import argparse
import importlib.util
import json
import time
import go_rules as go
import opening_book as ob
from search_core import OriginalSearch, clear_caches


def actual_action(module, state, depth):
    stones = sum(v != 0 for v in state.board)
    if state.turn == 1 and stones == 0:
        return 12
    if state.turn == 2 and stones == 1:
        return 11 if state.board[12] == 1 else 12
    board = [list(state.board[r:r + 5]) for r in range(0, 25, 5)]
    previous = [list(state.previous[r:r + 5]) for r in range(0, 25, 5)]
    _, move = module.minimax(board, previous, depth or module.get_dynamic_depth(stones),
                             -float("inf"), float("inf"), True, state.turn, state.turn)
    return go.PASS if move is None or move == "PASS" else move[0] * 5 + move[1]


def game(key, first_action, own_depth, opponent_depth, actual=None, seconds=0, cold=False):
    state = ob.scenario_state(key)
    color = state.turn
    state = go.advance(state, first_action)
    while not go.terminal(state):
        if cold:
            clear_caches()
        if state.turn == color:
            search = OriginalSearch(state.turn, seconds or None,
                                    seconds + 1.0 if seconds else None)
            point = search.choose(state, own_depth)
        elif actual is not None:
            point = actual_action(actual, state, opponent_depth)
        else:
            point = OriginalSearch(state.turn).choose(state, opponent_depth)
        state = go.advance(state, point)
    return go.margin(state, color)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", required=True)
    parser.add_argument("--depths", default="2,3,4,0", help="0=original full dynamic 4/5/6")
    parser.add_argument("--rollout-depth", type=int, default=0)
    parser.add_argument("--white-openings", default="12,7,6")
    parser.add_argument("--actual-original", help="Optional actual .py file for opponent, slower")
    parser.add_argument("--seconds", type=float, default=0,
                        help="Own per-move CPU budget; 0=finish target depth")
    parser.add_argument("--cold", action="store_true", help="Clear caches each turn to simulate process restarts")
    parser.add_argument("--out", default="evaluation_report.json")
    args = parser.parse_args()
    depths = list(dict.fromkeys(int(d) for d in args.depths.split(",")))
    openings = list(dict.fromkeys(int(p) for p in args.white_openings.split(",")))
    if any(d < 0 for d in depths) or any(not 0 <= p < 25 for p in openings) or args.seconds < 0:
        parser.error("Invalid depths/openings")
    book = ob.load(args.book)
    actual = None
    if args.actual_original:
        spec = importlib.util.spec_from_file_location("actual_uploaded_stage1", args.actual_original)
        actual = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(actual)
    keys = ["black_start"] + ["white_after_{}".format(p) for p in openings]
    report = {"book": args.book, "own_depth": args.rollout_depth,
              "seconds_per_move": args.seconds, "cold_each_turn": args.cold,
              "opponent": args.actual_original or "fast_equivalent_original",
              "cases": [], "notes": "Finite distinct protocols, not hidden-agent win rates"}
    started = time.perf_counter()
    for depth in depths:
        for key in keys:
            old = ob.default_action(key)
            new = book["policy"].get(key, old)
            before = game(key, old, args.rollout_depth, depth, actual, args.seconds, args.cold)
            after = before if old == new else game(key, new, args.rollout_depth, depth, actual,
                                                  args.seconds, args.cold)
            row = {"scenario": key, "opponent_depth": depth, "original_move": list(divmod(old, 5)),
                   "learned_move": list(divmod(new, 5)), "original_margin": before,
                   "learned_margin": after}
            report["cases"].append(row)
            print("depth={} {} original={:+.1f} learned={:+.1f} action={} -> {}".format(
                depth, key, before, after, divmod(old, 5), divmod(new, 5)), flush=True)
    n = len(report["cases"])
    original_wins = sum(r["original_margin"] > 0 for r in report["cases"])
    learned_wins = sum(r["learned_margin"] > 0 for r in report["cases"])
    report["summary"] = {"cases": n, "original_wins": original_wins, "learned_wins": learned_wins,
                          "elapsed_seconds": time.perf_counter() - started}
    with open(args.out, "w") as stream:
        json.dump(report, stream, indent=2)
    print("Distinct protocol cases: {}. Original wins {}/{}, learned wins {}/{}.".format(
        n, original_wins, n, learned_wins, n), flush=True)
    print("Saved {}. No conclusion about Vocareum hidden opponents can be drawn yet.".format(args.out))


if __name__ == "__main__":
    main()
