"""Checks against actual uploaded baseline, game rules and deployment files."""
import ast
import importlib.util
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
import go_rules as go
import opening_book as ob
from search_core import OriginalSearch, children, evaluate, clear_caches
from select_validated import select


class Tests(unittest.TestCase):
    def test_uploaded_original(self):
        spec = importlib.util.spec_from_file_location("actual_original", "stage1_original.py")
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        rng, states = random.Random(566), []
        for _ in range(3):
            state = go.initial()
            for ply in range(22):
                actions = children(state.board, state.previous, state.turn)
                if not actions:
                    break
                if ply in (3, 7, 12, 17, 21):
                    states.append(state)
                state = go.advance(state, rng.choice(actions)[0])
        for index, state in enumerate(states):
            board = [list(state.board[r:r + 5]) for r in range(0, 25, 5)]
            previous = [list(state.previous[r:r + 5]) for r in range(0, 25, 5)]
            for point in range(25):
                self.assertEqual(original.is_valid_move(board, previous, point // 5,
                                 point % 5, state.turn), go.play_board(state.board,
                                 state.previous, point, state.turn) is not None)
            self.assertEqual(original.evaluate_board(board, state.turn), evaluate(state.board, state.turn))
            depth = 3 if index < 6 else 2
            value, move = original.minimax(board, previous, depth, -float("inf"),
                                           float("inf"), True, state.turn, state.turn)
            fast_value, fast_move = OriginalSearch(state.turn).minimax(state.board,
                state.previous, depth, -float("inf"), float("inf"), state.turn)
            point = go.PASS if move == "PASS" else move[0] * 5 + move[1]
            self.assertEqual((value, point), (fast_value, fast_move))

    def test_ko_capture_suicide(self):
        empty = (0,) * 25
        board = list(empty)
        for p in (1, 5, 11):
            board[p] = 1
        for p in (6, 2, 12, 8):
            board[p] = 2
        before = tuple(board)
        after = go.play_board(before, empty, 7, 1)
        self.assertEqual(after[6], 0)
        self.assertIsNone(go.play_board(after, before, 6, 2))
        self.assertEqual(go.play_board(after, empty, 6, 2), before)
        surrounded = list(empty)
        for p in (7, 11, 13, 17):
            surrounded[p] = 2
        self.assertIsNone(go.play_board(tuple(surrounded), empty, 12, 1))

    def test_gate_and_opening_scope(self):
        book = ob.new_book([2, 4], 0)
        for point in (12, 7):
            for depth in (2, 4):
                ob.observe(book, "black_start", point, depth, 0.5)
        ob.update_policy(book)
        # Larger margins with the same wins are not sufficient to replace original.
        self.assertNotIn("black_start", book["policy"])
        book["statistics"]["black_start"]["12"]["4"]["wins"] = 0
        ob.update_policy(book)
        self.assertEqual(book["policy"]["black_start"], 7)
        s = go.advance(go.initial(), 12)
        self.assertIsNone(ob.select(book, 2, s.previous, s.board))
        s = go.advance(s, 11)
        self.assertIsNone(ob.select(book, 1, s.previous, s.board))

    def test_subprocess_book_and_fallback(self):
        root = Path(__file__).resolve().parent
        book = ob.load(str(root / "opening_book.json"))
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for name in ("my_player3.py", "search_core.py", "go_rules.py", "opening_book.py", "opening_book.json"):
                shutil.copyfile(str(root / name), str(work / name))
            def run(state):
                text = str(state.turn) + "\n" + "\n".join(
                    "".join(map(str, b[r:r + 5])) for b in (state.previous, state.board)
                    for r in range(0, 25, 5)) + "\n"
                (work / "input.txt").write_text(text)
                subprocess.run([sys.executable, "my_player3.py"], cwd=str(work), check=True, timeout=10)
                output = (work / "output.txt").read_text().strip()
                if output == "PASS":
                    return go.PASS
                row, col = map(int, output.split(","))
                return row * 5 + col
            self.assertEqual(run(go.initial()), book["policy"]["black_start"])
            white_state = go.advance(go.initial(), 12)
            self.assertEqual(run(white_state), 11)
            other_white_state = go.advance(go.initial(), 7)
            expected = book["policy"].get("white_after_7", 12)
            self.assertEqual(run(other_white_state), expected)
            midgame = go.advance(white_state, 11)
            self.assertIsNotNone(go.play_board(midgame.board, midgame.previous, run(midgame), midgame.turn))

    def test_timed_fallback(self):
        state = go.advance(go.advance(go.initial(), 12), 11)
        clear_caches()
        search = OriginalSearch(state.turn, cpu_seconds=0.01, wall_seconds=0.1)
        start = time.process_time()
        move = search.choose(state)
        self.assertIsNotNone(go.play_board(state.board, state.previous, move, state.turn))
        self.assertLess(time.process_time() - start, 0.2)

    def test_validation_rejects_win_regression(self):
        book = ob.new_book([2, 4], 0)
        book["policy"] = {"black_start": 7}
        report = {"book": "fixture", "cases": [
            {"scenario": "black_start", "learned_move": [1, 2],
             "original_margin": -0.5, "learned_margin": 0.5},
            {"scenario": "black_start", "learned_move": [1, 2],
             "original_margin": 0.5, "learned_margin": -0.5}]}
        decisions = select(book, report)
        self.assertFalse(decisions[0]["activated"])
        self.assertEqual(book["policy"], {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
