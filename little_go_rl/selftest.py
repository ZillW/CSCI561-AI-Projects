"""Basic regression checks, including an independent full-board rule reference."""
import ast
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import my_player3 as go
from train import learn_episode


def reference(board, previous, point, color):
    if board[point]:
        return None
    grid = list(board)
    grid[point] = color
    def group(start):
        todo, seen, air = [start], {start}, set()
        while todo:
            p = todo.pop()
            r, c = divmod(p, 5)
            for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if not (0 <= rr < 5 and 0 <= cc < 5):
                    continue
                q = rr * 5 + cc
                if grid[q] == 0:
                    air.add(q)
                elif grid[q] == grid[start] and q not in seen:
                    seen.add(q)
                    todo.append(q)
        return seen, air
    visited, dead = set(), set()
    for p in range(25):
        if grid[p] == 3 - color and p not in visited:
            stones, air = group(p)
            visited.update(stones)
            if not air:
                dead.update(stones)
    for p in dead:
        grid[p] = 0
    result = tuple(grid)
    return None if not group(point)[1] or result == previous else result


class Tests(unittest.TestCase):
    def test_rules_and_ko(self):
        empty = (0,) * 25
        board = list(empty)
        for p in (1, 5, 11):
            board[p] = 1
        for p in (6, 2, 12, 8):
            board[p] = 2
        before = tuple(board)
        after = go.move_board(before, empty, 7, 1)
        self.assertEqual(after[6], 0)
        self.assertIsNone(go.move_board(after, before, 6, 2))
        self.assertEqual(go.move_board(after, empty, 6, 2), before)
        board = list(empty)
        for p in (7, 11, 13, 17):
            board[p] = 2
        self.assertIsNone(go.move_board(tuple(board), empty, 12, 1))

    def test_reference_games(self):
        rng = random.Random(561)
        for _ in range(20):
            state = go.initial_state()
            while not go.is_terminal(state):
                for p in range(25):
                    self.assertEqual(go.move_board(state.board, state.previous, p, state.turn),
                                     reference(state.board, state.previous, p, state.turn))
                _, state = rng.choice(go.legal_children(state))

    def test_terminal_and_scoring(self):
        state = go.advance(go.initial_state(), go.PASS)
        self.assertFalse(go.is_terminal(state))
        state = go.advance(state, go.PASS)
        self.assertTrue(go.is_terminal(state))
        self.assertEqual(go.outcome(state, go.WHITE), 1.0)
        self.assertEqual(go.outcome(state, go.BLACK), -1.0)
        self.assertTrue(go.is_terminal(state._replace(ply=24, passes=0)))

    def test_learning_and_roundtrip(self):
        model = go.new_model()
        _, state = go.choose(go.initial_state(), model, random.Random(1))
        before = go.prediction(model, state, go.BLACK)
        learn_episode(model, go.BLACK, [go.features(state, go.BLACK)], 1.0, 0.1)
        self.assertGreater(go.prediction(model, state, go.BLACK), before)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.json")
            go.save_model(path, model)
            self.assertEqual(go.load_model(path), model)

    def test_platform_subprocess(self):
        script = str(Path(go.__file__).resolve())
        # Model lookup is beside the script, so copy it into an isolated folder.
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory, "my_player3.py")
            target.write_bytes(Path(script).read_bytes())
            go.save_model(str(Path(directory, "weights.json")), go.new_model())
            Path(directory, "input.txt").write_text("1\n" + "00000\n" * 10)
            subprocess.run([sys.executable, str(target)], cwd=directory,
                           check=True, timeout=10)
            output = Path(directory, "output.txt").read_text().strip()
            r, c = map(int, output.split(","))
            self.assertTrue(0 <= r < 5 and 0 <= c < 5)
            self.assertEqual(json.loads(Path(directory, "rl_progress.json").read_text())["ply"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
