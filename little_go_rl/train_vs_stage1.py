"""Local add-on: train against original Stage 1; keep best validation model.

Place beside the existing my_player3.py, train.py, evaluate.py and stage1_original.py.
Uses the existing model format unchanged. Python 3.7, standard library only.
"""
import argparse
import copy
import csv
import importlib.util
import os
import random
import time

import my_player3 as go
from evaluate import baseline_move
from train import learn_episode, opponent_move


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("stage1_training_opponent", path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot import Stage 1 file: " + path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("minimax", "get_dynamic_depth"):
        if not callable(getattr(module, name, None)):
            raise ValueError("Stage 1 file must provide " + name)
    return module


def validate(model, baseline, depth, games, seed):
    # Fixed protocol for model selection. Do not confuse this reused validation
    # set with an independent test, or with official hidden opponents.
    rng = random.Random(seed)
    wins = {go.BLACK: 0, go.WHITE: 0}
    for game in range(games):
        color = go.BLACK if game % 2 == 0 else go.WHITE
        state = go.initial_state()
        while not go.is_terminal(state):
            if state.turn == color:
                _, state = go.choose(state, model, rng, epsilon=0.0)
            else:
                _, state = baseline_move(baseline, state, depth)
        wins[color] += int(go.outcome(state, color) > 0)
    black = wins[go.BLACK] / (games // 2)
    white = wins[go.WHITE] / (games // 2)
    return (black + white) / 2.0, min(black, white), black, white


def consider_best(model, result, best_result, path):
    # Highest total win rate; ties prefer a better weaker color.
    # Strict improvement only. Always retain the starting model if no gain.
    if best_result is None or result[:2] > best_result[:2]:
        go.save_model(path, model)
        return result, True
    return best_result, False


def run(args):
    baseline = load_baseline(args.baseline)
    model = go.load_model(args.resume)
    snapshot = copy.deepcopy(model)
    rng = random.Random(args.seed)
    start = time.perf_counter()
    print("Validating starting model against Stage 1 (depth={})...".format(
        args.baseline_depth), flush=True)
    result = validate(model, baseline, args.baseline_depth, args.val_games, args.val_seed)
    best_result, _ = consider_best(model, result, None, args.best)
    print("START total={:.1%} black={:.1%} white={:.1%}; saved {}".format(
        result[0], result[2], result[3], args.best), flush=True)
    finished, wins = 0, 0
    log_path = os.path.splitext(args.out)[0] + "_validation.csv"
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    header = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    last_validated = 0
    try:
        with open(log_path, "a", newline="") as stream:
            writer = csv.writer(stream)
            if header:
                writer.writerow(["episodes", "total", "black", "white", "new_best"])
            writer.writerow([model["episodes"], result[0], result[2], result[3], True])
            for _ in range(args.episodes):
                color = go.BLACK if model["episodes"] % 2 == 0 else go.WHITE
                # The original model is now explicitly part of training.
                kind = rng.choices(["stage1", "greedy", "snapshot"],
                                   weights=[70, 20, 10])[0]
                state, samples = go.initial_state(), []
                while not go.is_terminal(state):
                    if state.turn == color:
                        _, child = go.choose(state, model, rng, epsilon=args.epsilon)
                        samples.append(go.features(child, color))
                    elif kind == "stage1":
                        # Slight opponent exploration only in TRAINING; this
                        # broadens positions beyond one deterministic opening.
                        if rng.random() < args.opponent_epsilon:
                            _, child = rng.choice(go.legal_children(state))
                        else:
                            _, child = baseline_move(baseline, state, args.baseline_depth)
                    else:
                        _, child = opponent_move(state, kind, snapshot, rng)
                    state = child
                reward = go.outcome(state, color)
                learn_episode(model, color, samples, reward, args.alpha)
                model["episodes"] += 1
                finished += 1
                wins += int(reward > 0)
                if finished % args.eval_every == 0 or finished == args.episodes:
                    go.save_model(args.out, model)
                    print("episodes={} new_games={} training_win={:.1%}; validating...".format(
                        model["episodes"], finished, wins / finished), flush=True)
                    result = validate(model, baseline, args.baseline_depth,
                                      args.val_games, args.val_seed)
                    best_result, changed = consider_best(model, result, best_result, args.best)
                    last_validated = finished
                    writer.writerow([model["episodes"], result[0], result[2], result[3], changed])
                    stream.flush()
                    snapshot = copy.deepcopy(model)
                    print("VALIDATION total={:.1%} black={:.1%} white={:.1%}; "
                          "new_best={} best_total={:.1%}".format(
                              result[0], result[2], result[3], changed, best_result[0]), flush=True)
                elif finished % 50 == 0:
                    print("new_games={}/{} episodes={}".format(
                        finished, args.episodes, model["episodes"]), flush=True)
    except KeyboardInterrupt:
        print("Interrupted. Saving latest; best remains last validated winner.")
    finally:
        go.save_model(args.out, model)
    print("Latest: {} | Best on this validation protocol: {}".format(args.out, args.best))
    print("Completed {} additional games in {:.1f}s; last validated after {}.".format(
        finished, time.perf_counter() - start, last_validated))
    print("Best is selected on this Stage 1 validation only; no official strength guarantee.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", required=True)
    parser.add_argument("--baseline", default="stage1_original.py")
    parser.add_argument("--baseline-depth", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--out", default="weights_stage1_latest.json")
    parser.add_argument("--best", default="weights_stage1_best.json")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-games", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--epsilon", type=float, default=0.15)
    parser.add_argument("--opponent-epsilon", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=564)
    parser.add_argument("--val-seed", type=int, default=20261019)
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_every < 1 or args.val_games < 2 or args.val_games % 2:
        parser.error("episodes/eval-every must be positive, val-games positive/even")
    if args.baseline_depth < 0 or not 0 < args.alpha <= 1:
        parser.error("baseline-depth >=0, alpha in (0,1]")
    if not 0 <= args.epsilon <= 1 or not 0 <= args.opponent_epsilon <= 1:
        parser.error("epsilon values must be in [0,1]")
    paths = [os.path.normcase(os.path.abspath(p)) for p in
             (args.resume, args.out, args.best, args.baseline)]
    if len(set(paths)) != len(paths):
        parser.error("resume, out, best and baseline must be different files")
    if os.path.exists(args.out) or os.path.exists(args.best):
        parser.error("Output already exists: choose new --out and --best names to preserve previous runs")
    run(args)


if __name__ == "__main__":
    main()
