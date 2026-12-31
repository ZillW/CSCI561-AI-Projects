"""Faster implementation of the UPLOADED original policy.

Same evaluation, move order, search tree, first move rules, tie handling and
fixed-depth behavior. Does not introduce new PASS/terminal search semantics.
Runtime timeout is an additional deployment safeguard.
"""
import time
from functools import lru_cache
import go_rules as go

INF = float("inf")


@lru_cache(maxsize=30000)
def board_values(board):
    counts, liberties = [0, 0, 0], [0, 0, 0]
    visited = set()
    for point, color in enumerate(board):
        if not color or point in visited:
            continue
        stones, air = go.group(board, point)
        visited.update(stones)
        counts[color] += len(stones)
        liberties[color] += len(stones) * len(air)
    return counts[1], counts[2], liberties[1], liberties[2]


def evaluate(board, color):
    black, white, black_air, white_air = board_values(board)
    # Preserve floating-point arithmetic order of the original formula.
    if color == 1:
        return black - (white + 2.5) + (black_air - white_air) * 0.1
    return white + 2.5 - black + (white_air - black_air) * 0.1


@lru_cache(maxsize=20000)
def children(board, previous, color):
    result = []
    for point in go.ORDER:
        if board[point] == 0:
            after = go.play_board(board, previous, point, color)
            if after is not None:
                result.append((point, after))
    return tuple(result)


class SearchTimeout(Exception):
    pass


class OriginalSearch:
    def __init__(self, color, cpu_seconds=None, wall_seconds=None):
        self.color = color
        self.cpu_deadline = None if cpu_seconds is None else time.process_time() + cpu_seconds
        self.wall_deadline = None if wall_seconds is None else time.perf_counter() + wall_seconds
        self.completed_depth = 0

    def check(self):
        if ((self.cpu_deadline is not None and time.process_time() >= self.cpu_deadline)
                or (self.wall_deadline is not None and time.perf_counter() >= self.wall_deadline)):
            raise SearchTimeout()

    def minimax(self, board, previous, depth, alpha, beta, turn):
        self.check()
        if depth == 0:
            return evaluate(board, self.color), go.PASS
        moves = children(board, previous, turn)
        if not moves:
            return evaluate(board, self.color), go.PASS
        maximizing = turn == self.color
        best, best_move = (-INF if maximizing else INF), go.PASS
        for point, after in moves:
            value, _ = self.minimax(after, board, depth - 1, alpha, beta, 3 - turn)
            if (maximizing and value > best) or (not maximizing and value < best):
                best, best_move = value, point
            if maximizing:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if beta <= alpha:
                break
        return best, best_move

    def choose(self, state, depth=0):
        stones = sum(v != 0 for v in state.board)
        if state.turn == 1 and stones == 0:
            return 12
        if state.turn == 2 and stones == 1:
            return 11 if state.board[12] == 1 else 12
        target = depth or (4 if stones < 10 else 5 if stones < 15 else 6)
        moves = children(state.board, state.previous, state.turn)
        fallback = moves[0][0] if moves else go.PASS
        # Untimed training: exactly one fixed-depth search, matching original.
        if self.cpu_deadline is None and self.wall_deadline is None:
            _, move = self.minimax(state.board, state.previous, target, -INF, INF, state.turn)
            self.completed_depth = target
            return move
        # Whenever the target finishes, the answer matches the original.
        # Completed shallower searches provide a fallback if the target times out.
        for d in range(min(2, target), target + 1):
            try:
                _, move = self.minimax(state.board, state.previous, d, -INF, INF, state.turn)
            except SearchTimeout:
                break
            fallback, self.completed_depth = move, d
        return fallback


def clear_caches():
    children.cache_clear()
    board_values.cache_clear()
