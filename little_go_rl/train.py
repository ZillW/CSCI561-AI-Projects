"""Run: python train.py --episodes 100 --out weights.json"""
import argparse
import copy
import csv
import math
import os
import random
import time
import my_player3 as go


def greedy_value(state, color):
    # Matches the original evaluation's per-stone repeated liberty sum.
    total = go.margin(state, color)
    for p, stone in enumerate(state.board):
        if stone:
            air = len(go.group_liberties(state.board, p)[1])
            total += (0.1 if stone == color else -0.1) * air
    return total


def opponent_move(state, kind, snapshot, rng):
    children = go.legal_children(state)
    if kind == "random":
        return rng.choice(children)
    if kind == "greedy":
        scores = [(go.terminal_search_value(child, state.turn)
                   if go.is_terminal(child) else greedy_value(child, state.turn))
                  for _, child in children]
        best = max(scores)
        return rng.choice([item for item, score in zip(children, scores)
                           if abs(score - best) < 1e-9])
    model = go.new_model() if kind == "initial" else snapshot
    return go.choose(state, model, rng, epsilon=0.05)


def learn_episode(model, color, samples, reward, learning_rate):
    """Monte Carlo value regression: every visited own afterstate gets final z.

    The episode is generated with frozen weights; apply one averaged gradient
    afterward. No bootstrap, no Q table, no external ML framework.
    """
    weights = go.weights_for(model, color)
    gradient = [0.0] * len(weights)
    for x in samples:
        value = math.tanh(sum(w * v for w, v in zip(weights, x)))
        scale = (reward - value) * (1.0 - value * value)
        for j in range(len(weights)):
            gradient[j] += scale * x[j]
    for j in range(len(weights)):
        weights[j] += learning_rate * gradient[j] / max(1, len(samples))
    if not all(math.isfinite(w) for w in weights):
        raise ValueError("Training produced non-finite weights")


def run_training(args):
    rng = random.Random(args.seed)
    model = go.load_model(args.resume) if args.resume else go.new_model()
    snapshot = copy.deepcopy(model)
    started, finished, wins = time.perf_counter(), 0, 0
    counts = {"black": [0, 0], "white": [0, 0]}
    log_path = os.path.splitext(args.out)[0] + "_training.csv"
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    header = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    try:
        with open(log_path, "a", newline="") as stream:
            writer = csv.writer(stream)
            if header:
                writer.writerow(["episode", "color", "opponent", "epsilon", "reward", "plies"])
            for _ in range(args.episodes):
                number = model["episodes"]
                color = go.BLACK if number % 2 == 0 else go.WHITE
                epsilon = max(0.03, 0.25 * (0.9995 ** number))
                # Include a fixed opponent so snapshots are not the only target.
                kind = rng.choices(["random", "greedy", "initial", "snapshot"],
                                   weights=[20, 30, 20, 30])[0]
                state, samples = go.initial_state(), []
                while not go.is_terminal(state):
                    if state.turn == color:
                        _, child = go.choose(state, model, rng, epsilon=epsilon)
                        samples.append(go.features(child, color))
                    else:
                        _, child = opponent_move(state, kind, snapshot, rng)
                    state = child
                reward = go.outcome(state, color)
                learn_episode(model, color, samples, reward, args.alpha)
                model["episodes"] += 1
                finished += 1
                wins += int(reward > 0)
                label = "black" if color == go.BLACK else "white"
                counts[label][0] += int(reward > 0)
                counts[label][1] += 1
                writer.writerow([model["episodes"], label, kind,
                                 round(epsilon, 5), reward, state.ply])
                if finished % 200 == 0:
                    snapshot = copy.deepcopy(model)
                if finished % args.save_every == 0:
                    go.save_model(args.out, model)
                    folder = os.path.join(os.path.dirname(os.path.abspath(args.out)), "checkpoints")
                    checkpoint = os.path.join(folder, "weights_{:07d}.json".format(model["episodes"]))
                    go.save_model(checkpoint, model)
                    stream.flush()
                    elapsed = time.perf_counter() - started
                    speed = finished / max(elapsed, 0.001)
                    print("episodes={} training_win={:.1%} black={}/{} white={}/{} "
                          "games/sec={:.2f} eta_minutes={:.1f}".format(
                              model["episodes"], wins / finished,
                              *counts["black"], *counts["white"], speed,
                              (args.episodes - finished) / speed / 60.0), flush=True)
    except KeyboardInterrupt:
        print("Interrupted; saving completed episodes.")
    finally:
        go.save_model(args.out, model)
    elapsed = time.perf_counter() - started
    print("Saved {} ({} total episodes). {:.1f}s for {} new episodes.".format(
        args.out, model["episodes"], elapsed, finished), flush=True)
    print("Training win rate is NOT an independent evaluation result.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000,
                        help="Number of additional games this run")
    parser.add_argument("--out", default="weights.json")
    parser.add_argument("--resume", help="Existing weights file; continue from it")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=561)
    parser.add_argument("--save-every", type=int, default=100)
    args = parser.parse_args()
    if args.episodes <= 0 or args.save_every <= 0 or not 0 < args.alpha <= 1:
        parser.error("episodes/save-every must be positive; alpha must be in (0,1]")
    run_training(args)


if __name__ == "__main__":
    main()
