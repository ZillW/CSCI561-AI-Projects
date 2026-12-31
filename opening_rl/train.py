"""Train only the opening action; original multi-step search plays the rest."""
import argparse
import os
import random
import time
import go_rules as go
import opening_book as ob
from search_core import OriginalSearch


def rollout(key, action, own_depth, opponent_depth):
    state = ob.scenario_state(key)
    color = state.turn
    state = go.advance(state, action)
    while not go.terminal(state):
        depth = own_depth if state.turn == color else opponent_depth
        point = OriginalSearch(state.turn).choose(state, depth)
        state = go.advance(state, point)
    return go.margin(state, color)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="book_candidate.json")
    parser.add_argument("--resume")
    parser.add_argument("--depths", default="2,4", help="Training opponent search depths")
    parser.add_argument("--rollout-depth", type=int, default=0, help="Own search depth after opening; 0=original dynamic 4/5/6")
    parser.add_argument("--white-openings", default="12", help="Black opening indices to learn White replies to")
    parser.add_argument("--seed", type=int, default=565)
    args = parser.parse_args()
    depths = sorted(set(int(d) for d in args.depths.split(",")))
    white_openings = sorted(set(int(d) for d in args.white_openings.split(",")))
    if not depths or min(depths) < 0 or args.rollout_depth < 0 or any(not 0 <= p < 25 for p in white_openings):
        parser.error("Invalid depths or opening indices")
    if not args.resume and os.path.exists(args.out):
        parser.error("Output exists: use --resume or choose a new --out name")
    book = ob.load(args.resume) if args.resume else ob.new_book(depths, args.rollout_depth)
    if not set(book["depths"]).issubset(set(depths)) or book["rollout_depth"] != args.rollout_depth:
        parser.error("Resume must retain existing opponent depths and the same rollout-depth")
    # Adding a genuinely new opponent depth generates new evidence; completed
    # deterministic combinations are retained rather than repeated.
    book["depths"] = depths
    keys = ["black_start"] + ["white_after_{}".format(p) for p in white_openings]
    tasks = []
    for key in keys:
        state = ob.scenario_state(key)
        for point in go.ORDER:
            if go.play_board(state.board, state.previous, point, state.turn) is not None:
                for depth in depths:
                    recorded = book["statistics"].get(key, {}).get(str(point), {}).get(str(depth))
                    if not recorded:
                        tasks.append((key, point, depth))
    random.Random(args.seed).shuffle(tasks)
    print("{} new opening-action/opponent combinations. Each runs a FULL game.".format(len(tasks)), flush=True)
    print("Repeated identical deterministic rollouts add no new evidence; already completed tasks are skipped.", flush=True)
    start, completed = time.perf_counter(), 0
    try:
        for key, point, depth in tasks:
            result = rollout(key, point, args.rollout_depth, depth)
            ob.observe(book, key, point, depth, result)
            ob.update_policy(book)
            ob.save(args.out, book)
            completed += 1
            print("{}/{} key={} action={} opponent_depth={} final_margin={:+.1f}".format(
                completed, len(tasks), key, divmod(point, 5), depth, result), flush=True)
    except KeyboardInterrupt:
        print("Interrupted; completed games are saved. Resume to finish missing combinations.")
    finally:
        ob.update_policy(book)
        ob.save(args.out, book)
    print("Saved {}. {} new games in {:.1f}s.".format(args.out, completed, time.perf_counter() - start))
    for key, point in sorted(book["policy"].items()):
        value = ob.action_value(book, key, point)
        print("{} -> {} training_win={:.1%} mean_margin={:+.1f}".format(
            key, divmod(point, 5), value[0], value[1]))
    for key, decision in sorted(book.get("decisions", {}).items()):
        if not decision["activated"]:
            print("{}: no higher training win rate; retain ORIGINAL opening".format(key))
    print("Training fit only. Run evaluate.py on other opponent depths before deployment.")


if __name__ == "__main__":
    main()
