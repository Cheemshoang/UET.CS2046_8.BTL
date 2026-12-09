import random
import unittest
from unittest.mock import patch
from pathlib import Path

from src.games.xiangqi import Xiangqi
from src.strategies.minimax import MinimaxAgent


class PureNNUEConfigTests(unittest.TestCase):
    def test_shipped_xiangqi_checkpoint_uses_native_pure_evaluation(self):
        from src.neural.cpp_bridge import get_cpp_lib

        if get_cpp_lib() is None:
            self.skipTest("Native C++ backend is not installed")
        weights = Path(__file__).resolve().parents[1] / "src/neural/weights/pure_rl/nnue_xiangqi.nnue"
        game = Xiangqi()
        state = game.initial_state()
        bot = MinimaxAgent(game, eval_mode="pure_nnue", pvs=True, nnue_weights=str(weights))
        decision = bot.select_move(state, game.legal_moves(state), {"depth": 2}, random.Random(42))
        self.assertIn(decision.move, game.legal_moves(state))
        self.assertEqual(decision.metrics["backend"], "cpp17")
        self.assertEqual(decision.metrics["eval_mode"], "pure_nnue")

    def test_missing_backend_never_falls_back_to_heuristic(self):
        game = Xiangqi()
        state = game.initial_state()
        bot = MinimaxAgent(game, eval_mode="pure_nnue", pvs=True)
        with patch("src.neural.cpp_bridge.get_cpp_lib", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "refusing heuristic fallback"):
                bot.select_move(state, game.legal_moves(state), {"depth": 1}, random.Random(42))

    def test_missing_checkpoint_is_not_initialized_or_replaced(self):
        game = Xiangqi()
        state = game.initial_state()
        bot = MinimaxAgent(game, eval_mode="pure_nnue", nnue_weights="missing-pure-nnue.nnue")
        with patch("src.neural.cpp_bridge.get_cpp_lib"):
            with self.assertRaises(FileNotFoundError):
                bot.select_move(state, game.legal_moves(state), {"depth": 1}, random.Random(42))
