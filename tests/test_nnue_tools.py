import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import evaluate_external_elo as external
from scripts import train_parallel_pure_rl as training
from src.games.connect_n import ConnectN
from src.neural.cpp_bridge import get_cpp_lib
from src.strategies.mcts import ROLLOUT_POLICIES, UCT_VARIANTS


class NNUEToolTests(unittest.TestCase):
    def test_supported_streams_and_mcts_options(self):
        self.assertEqual(set(training.STREAM_CONFIG_BY_ID),
                         {"gomoku_pvs_nnue", "xiangqi_pvs_nnue", "ttt_pvs_nnue"})
        self.assertEqual(len(training.MAJOR_STREAMS), 2)
        self.assertEqual(set(UCT_VARIANTS),
                         {"standard", "no_sqrt", "no_log", "ucb1_tuned", "progressive_bias", "puct"})
        self.assertEqual(set(ROLLOUT_POLICIES), {"random", "heuristic", "nnue"})

    def test_nnue_roster_and_native_checkpoint(self):
        if get_cpp_lib() is None:
            self.skipTest("Native backend is not installed")
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            milestone = Path(tmp) / "0h"
            milestone.mkdir()
            shutil.copyfile(root / "src/neural/weights/pure_rl/nnue_ttt.nnue",
                            milestone / "nnue_ttt.nnue")
            roster = external._build_internal_roster(Path(tmp), "tic_tac_toe", pure_neural=True)
            learned = [entry for entry in roster if entry["milestone"] == "0h"]
            self.assertEqual([entry["kind"] for entry in learned], ["pvs"])
            try:
                bot, budget = external._worker_get_internal_bot("tic_tac_toe", learned[0]["spec"])
                game = ConnectN()
                state = game.initial_state()
                decision = bot.select_move(state, game.legal_moves(state), budget, random.Random(42))
                self.assertEqual(decision.metrics["backend"], "cpp17")
                self.assertEqual(decision.metrics["eval_mode"], "pure_nnue")
            finally:
                external._cleanup_ext_worker_cache()

    def test_report_retains_controlled_nnue_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, md_path = external.export_external_elo_reports(
                Path(tmp), [], [], {}, {("0h", "pvs_vs_heur"): {"points": 7.5, "games": 12}},
                None, [], [], {}, {}, [], 6, 200, 100, 6, 12)
            self.assertTrue(csv_path.is_file())
            self.assertIn("| 0h | 7.5 | 12 |", md_path.read_text(encoding="utf-8"))
