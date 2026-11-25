import csv
import json
from pathlib import Path
import random
import tempfile
import unittest

from src.analysis.minimax import compare_minimax
from src.games.connect_n import ConnectN
from src.strategies.minimax import MinimaxAgent


class ComparisonTests(unittest.TestCase):
    def test_all_reachable_3x3_positions_at_depth_two(self):
        game = ConnectN()
        stack, seen = [game.initial_state()], set()
        while stack:
            state = stack.pop()
            if state.board in seen:
                continue
            seen.add(state.board)
            if game.outcome(state) is not None:
                continue
            legal = game.legal_moves(state)
            plain = MinimaxAgent(game, alpha_beta=False).select_move(state, legal, {"depth": 2}, random.Random(1))
            pruned = MinimaxAgent(game).select_move(state, legal, {"depth": 2}, random.Random(1))
            self.assertEqual(plain.metrics["candidates"], pruned.metrics["candidates"])
            self.assertLessEqual(pruned.metrics["nodes"], plain.metrics["nodes"])
            self.assertEqual(plain.metrics["cutoffs"], 0)
            stack.extend(game.apply_move(state, move) for move in legal)

    def test_preset_reports_same_positions_and_scores(self):
        preset = Path(__file__).resolve().parents[1] / "configs/minimax-comparison.json"
        with tempfile.TemporaryDirectory() as folder:
            result = compare_minimax(preset, folder)
            with result.open(encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 12)
            for plain, pruned in zip(rows[::2], rows[1::2]):
                self.assertEqual(plain["score"], pruned["score"])
                self.assertEqual(plain["to_move"], pruned["to_move"])
                self.assertLessEqual(int(pruned["nodes"]), int(plain["nodes"]))
        with self.assertRaises(ValueError):
            MinimaxAgent(ConnectN(), alpha_beta="false")
