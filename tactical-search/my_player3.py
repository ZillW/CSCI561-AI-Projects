"""Little-Go tactical search, Python 3.7, standard library only.

Reads input.txt and writes output.txt. No external code/model files required.
agent_history.json is a small automatic per-game counter, not a debug log.
"""
import json
import os
import sys
import time
from functools import lru_cache

FULL = (1 << 25) - 1
LEFT = sum(1 << (r * 5) for r in range(5))
RIGHT = LEFT << 4
POP = bytes(bin(i).count("1") for i in range(65536))
ORDER = (12, 7, 11, 13, 17, 6, 8, 16, 18, 2, 10, 22, 14,
         1, 5, 3, 15, 21, 9, 23, 19, 0, 4, 20, 24)
BIT = tuple(1 << p for p in range(25))
CPU_BUDGET = 2.0
WALL_BUDGET = 3.0
MAX_DEPTH = 12
HISTORY = "agent_history.json"
INF = 1e20


def count(mask):
    return POP[mask & 65535] + POP[mask >> 16]


def adjacent(mask):
    return (((mask & ~LEFT) >> 1) | ((mask & ~RIGHT) << 1)
            | (mask >> 5) | ((mask << 5) & FULL))


NEIGHBOR = tuple(adjacent(bit) for bit in BIT)
POSITION = tuple(4 - abs(p // 5 - 2) - abs(p % 5 - 2) for p in range(25))


@lru_cache(maxsize=256)
def groups(stones, occupied):
    empty = FULL ^ occupied
    remaining = stones
    result = []
    while remaining:
        group = remaining & -remaining
        while True:
            expanded = group | (adjacent(group) & stones)
            if expanded == group:
                break
            group = expanded
        result.append((group, adjacent(group) & empty))
        remaining &= ~group
    return tuple(result)


@lru_cache(maxsize=128)
def legal_moves(black, white, previous_black, previous_white, turn):
    occupied = black | white
    empty = FULL ^ occupied
    own, opponent = (black, white) if turn == 1 else (white, black)
    ours = groups(own, occupied)
    theirs = groups(opponent, occupied)
    capture_at, rescue_at, threats = {}, {}, {}
    for stones, air in theirs:
        if air and not air & (air - 1):
            capture_at[air] = capture_at.get(air, 0) | stones
        elif count(air) == 2:
            for point in (air & -air, air ^ (air & -air)):
                threats[point] = threats.get(point, 0) + count(stones)
    for stones, air in ours:
        if air and not air & (air - 1):
            rescue_at[air] = rescue_at.get(air, 0) + count(stones)
    result = []
    for point in ORDER:
        bit = BIT[point]
        if not empty & bit:
            continue
        captured = capture_at.get(bit, 0)
        # Capture creates a liberty. Otherwise use adjacent emptiness or an
        # adjacent friendly group's remaining liberty after this placement.
        if not captured and not NEIGHBOR[point] & empty:
            alive = False
            for stones, air in ours:
                if stones & NEIGHBOR[point] and air & ~bit:
                    alive = True
                    break
            if not alive:
                continue
        new_own, new_opponent = own | bit, opponent & ~captured
        b, w = (new_own, new_opponent) if turn == 1 else (new_opponent, new_own)
        if b == previous_black and w == previous_white:
            continue
        captures = count(captured)
        rescues = rescue_at.get(bit, 0)
        priority = 100 * captures + 30 * rescues + 4 * threats.get(bit, 0) + POSITION[point]
        if not captured and NEIGHBOR[point] & own == NEIGHBOR[point]:
            priority -= 20
        result.append((point, b, w, priority, bool(captures or rescues)))
    # PASS is always legal; two consecutive passes are checked by the search.
    result.append((-1, black, white, -100, False))
    return tuple(result)


def final_margin(black, white, turn):
    margin = count(black) - count(white) - 2.5
    return margin if turn == 1 else -margin


def terminal_score(black, white, turn):
    margin = final_margin(black, white, turn)
    return (100000 if margin > 0 else -100000 if margin < 0 else 0) + 100 * margin


@lru_cache(maxsize=256)
def statistics(black, white):
    occupied = black | white
    result = []
    for own in (black, white):
        weighted, capped, danger, weak, center = 0, 0, 0, 0, 0
        for stones, air in groups(own, occupied):
            size, liberties = count(stones), count(air)
            weighted += size * liberties
            capped += min(liberties, 6)
            if liberties == 1:
                danger += size
            elif liberties == 2:
                weak += size
        rest = own
        while rest:
            bit = rest & -rest
            center += POSITION[bit.bit_length() - 1]
            rest ^= bit
        result.append((weighted, capped, danger, weak, center))
    return result[0], result[1]


class Timeout(Exception):
    pass


class Agent:
    def __init__(self, cpu_budget=CPU_BUDGET, wall_budget=WALL_BUDGET,
                 danger_weight=60.0, weak_weight=10.0, liberty_weight=10.0):
        self.cpu_deadline = time.process_time() + cpu_budget
        self.wall_deadline = time.perf_counter() + wall_budget
        self.danger_weight = danger_weight
        self.weak_weight = weak_weight
        self.liberty_weight = liberty_weight
        self.table = {}
        self.nodes = 0
        self.completed_depth = 0
        self.solved = False

    def check(self, force=False):
        if force or self.nodes % 128 == 0:
            if (time.process_time() >= self.cpu_deadline or
                    time.perf_counter() >= self.wall_deadline):
                raise Timeout()

    def evaluate(self, black, white, turn, remaining):
        b, w = statistics(black, white)
        # Reduce nonterminal liberty influence as the exact 24-ply limit nears.
        phase = 1.0 if remaining < 0 else min(1.0, max(0.2, remaining / 8.0))
        value = (100 * (count(black) - count(white) - 2.5)
                 + self.liberty_weight * phase * (b[0] - w[0])
                 + 2.0 * (b[1] - w[1])
                 - self.danger_weight * (b[2] - w[2])
                 - self.weak_weight * (b[3] - w[3])
                 + phase * (b[4] - w[4]))
        return value if turn == 1 else -value

    def search(self, black, white, pb, pw, turn, remaining, passes, depth, alpha, beta):
        self.nodes += 1
        self.check()
        if remaining == 0 or passes >= 2:
            return terminal_score(black, white, turn), -1
        if depth <= 0:
            return self.evaluate(black, white, turn, remaining), -1
        key = (black, white, pb, pw, turn, remaining, passes)
        entry = self.table.get(key)
        old_alpha, old_beta = alpha, beta
        hint = -2
        if entry is not None:
            saved_depth, value, flag, hint = entry
            if saved_depth >= depth:
                if flag == 0:
                    return value, hint
                if flag == 1:
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value, hint
        moves = legal_moves(black, white, pb, pw, turn)
        moves = sorted(moves, key=lambda item: (item[0] == hint, item[3]), reverse=True)
        best, action = -INF, -1
        next_remaining = remaining - 1 if remaining > 0 else -1
        for point, b, w, _, _ in moves:
            value, _ = self.search(b, w, black, white, 3 - turn, next_remaining,
                                   passes + 1 if point == -1 else 0,
                                   depth - 1, -beta, -alpha)
            value = -value
            if value > best:
                best, action = value, point
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        flag = -1 if best <= old_alpha else 1 if best >= old_beta else 0
        if len(self.table) < 2048 or key in self.table:
            self.table[key] = (depth, best, flag, action)
        return best, action

    def choose(self, black, white, pb, pw, turn, remaining=-1, passes=0,
               max_depth=MAX_DEPTH, opening=True):
        if opening and not pb and not pw:
            if turn == 1 and not black and not white:
                return 8  # Retain v2's learned Black opening (1,3).
            if turn == 2 and count(black) == 1 and not white:
                if black == BIT[12]:
                    return 11
                if black == BIT[7]:
                    return 17
                return 12
        moves = legal_moves(black, white, pb, pw, turn)
        best = max(moves, key=lambda item: item[3])[0]
        if remaining == 0 or passes >= 2:
            return -1
        limit = max_depth if remaining < 0 else min(max_depth, remaining)
        for depth in range(1, limit + 1):
            try:
                self.check(force=True)
                value, point = self.search(black, white, pb, pw, turn, remaining,
                                            passes, depth, -INF, INF)
            except Timeout:
                break
            best, self.completed_depth = point, depth
            if depth == remaining:
                self.solved = True
                break
        return best


def encode(rows):
    black = white = 0
    for p, value in enumerate(v for row in rows for v in row):
        if int(value) == 1:
            black |= BIT[p]
        elif int(value) == 2:
            white |= BIT[p]
    return black, white


def read_input():
    with open("input.txt", "r") as stream:
        lines = [line.strip() for line in stream if line.strip()]
    if len(lines) != 11 or lines[0] not in ("1", "2"):
        raise ValueError("Invalid input.txt")
    if any(len(row) != 5 or any(c not in "012" for c in row) for row in lines[1:]):
        raise ValueError("Invalid board")
    pb, pw = encode(lines[1:6])
    black, white = encode(lines[6:11])
    return int(lines[0]), pb, pw, black, white


def progress(turn, pb, pw, black, white):
    if turn == 1 and not (pb | pw | black | white):
        return 0, 0
    if turn == 2 and not (pb | pw | white) and count(black) <= 1:
        return 1, int(black == 0)
    opponent_passed = int(pb == black and pw == white)
    try:
        with open(HISTORY, "r") as stream:
            saved = json.load(stream)
        ply, old_passes = saved["ply"], saved["passes"]
        if (saved["color"] != turn or saved["after"] != [pb, pw]
                or type(ply) is not int or not 0 < ply < 24
                or type(old_passes) is not int or old_passes not in (0, 1)):
            raise ValueError("Unmatched history")
        if not opponent_passed:
            if not any(b == black and w == white for _, b, w, _, _ in
                       legal_moves(pb, pw, saved["before"][0], saved["before"][1], 3 - turn)):
                raise ValueError("Unmatched opponent move")
        return ply + 1, old_passes + 1 if opponent_passed else 0
    except (OSError, ValueError, KeyError, TypeError):
        # Missing state must not create a false 24-ply terminal.
        return None, opponent_passed


def main():
    turn, pb, pw, black, white = read_input()
    ply, passes = progress(turn, pb, pw, black, white)
    agent = Agent()
    root_moves = legal_moves(black, white, pb, pw, turn)
    backup = max(root_moves, key=lambda item: item[3])[0]
    try:
        point = agent.choose(black, white, pb, pw, turn,
                             -1 if ply is None else 24 - ply, passes)
    except MemoryError:
        # A Python allocation failure must not prevent an already legal output.
        agent.table.clear()
        groups.cache_clear()
        legal_moves.cache_clear()
        statistics.cache_clear()
        point = backup
    selected = next((item for item in root_moves
                     if item[0] == point), None)
    if selected is None:
        raise ValueError("Selected illegal action")
    with open("output.txt", "w", newline="\n") as stream:
        stream.write("PASS\n" if point == -1 else "{},{}\n".format(*divmod(point, 5)))
    try:
        temporary = HISTORY + ".tmp"
        with open(temporary, "w") as stream:
            json.dump({"color": turn, "before": [black, white],
                       "after": [selected[1], selected[2]],
                       "ply": None if ply is None else ply + 1,
                       "passes": passes + 1 if point == -1 else 0}, stream)
        os.replace(temporary, HISTORY)
    except OSError:
        pass
    if os.environ.get("GO_DEBUG") == "1":
        print("depth={} nodes={} solved={} ply={}".format(
            agent.completed_depth, agent.nodes, agent.solved, ply), file=sys.stderr)


if __name__ == "__main__":
    main()
