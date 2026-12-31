"""Independent evaluation. No exploration or weight updates."""
import argparse
import importlib.util
import random
import time
import my_player3 as go
from train import greedy_value


def baseline_move(module, state, depth):
    board = [list(state.board[r:r + 5]) for r in range(0, 25, 5)]
    previous = [list(state.previous[r:r + 5]) for r in range(0, 25, 5)]
    stones = sum(v != 0 for v in state.board)
    if state.turn == go.BLACK and stones == 0:
        move = (2, 2)
    elif state.turn == go.WHITE and stones == 1:
        move = (2, 1) if board[2][2] == go.BLACK else (2, 2)
    else:
        actual_depth = module.get_dynamic_depth(stones) if depth == 0 else depth
        _, move = module.minimax(board, previous, actual_depth,
                                 -float("inf"), float("inf"), True,
                                 state.turn, state.turn)
    point = go.PASS if move is None or move == "PASS" else move[0] * 5 + move[1]
    return point, go.advance(state, point)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--games", type=int, default=100, help="Total, split equally by color")
    parser.add_argument("--seed", type=int, default=20261017)
    parser.add_argument("--depth", type=int, choices=[1, 3], default=1)
    parser.add_argument("--opponent", choices=["random", "greedy", "initial"], default="initial")
    parser.add_argument("--baseline", help="Optional original stage1 Python file")
    parser.add_argument("--baseline-depth", type=int, default=2,
                        help="2 for quick test; 0 for original dynamic depth (slow)")
    args = parser.parse_args()
    if args.games < 2 or args.games % 2 or args.baseline_depth < 0:
        parser.error("games must be positive/even; baseline-depth must be >=0")
    model = go.load_model(args.model)
    initial = go.new_model()
    baseline = None
    if args.baseline:
        spec = importlib.util.spec_from_file_location("original_baseline", args.baseline)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
    rng = random.Random(args.seed)
    records = {go.BLACK: [0, 0, 0], go.WHITE: [0, 0, 0]}
    started = time.perf_counter()
    for game in range(args.games):
        color = go.BLACK if game % 2 == 0 else go.WHITE
        state = go.initial_state()
        while not go.is_terminal(state):
            if state.turn == color:
                _, child = go.choose(state, model, rng, depth=args.depth)
            elif baseline:
                _, child = baseline_move(baseline, state, args.baseline_depth)
            elif args.opponent == "random":
                _, child = rng.choice(go.legal_children(state))
            elif args.opponent == "greedy":
                children = go.legal_children(state)
                scores = [(go.terminal_search_value(c, state.turn) if go.is_terminal(c)
                           else greedy_value(c, state.turn)) for _, c in children]
                best = max(scores)
                _, child = rng.choice([item for item, score in zip(children, scores)
                                       if abs(score - best) < 1e-9])
            else:
                _, child = go.choose(state, initial, rng, depth=args.depth)
            state = child
        result = go.outcome(state, color)
        records[color][0 if result > 0 else 1 if result < 0 else 2] += 1
        if (game + 1) % 10 == 0:
            print("Completed {}/{}".format(game + 1, args.games), flush=True)
    for color, name in ((go.BLACK, "Black"), (go.WHITE, "White")):
        wins, losses, ties = records[color]
        print("{}: win={} lose={} tie={} win_rate={:.1%}".format(
            name, wins, losses, ties, wins / (wins + losses + ties)))
    wins = sum(v[0] for v in records.values())
    print("Total win rate: {:.1%}; elapsed {:.1f}s".format(
        wins / args.games, time.perf_counter() - started))
    print("Local opponents are NOT Vocareum's hidden Q-Learning/Championship agents.")


if __name__ == "__main__":
    main()
