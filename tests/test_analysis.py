import json
from pathlib import Path
import tempfile
import unittest

from src.analysis.minimax_compare import evaluate_minimax_cases, run_minimax_comparison
from src.analysis.verify_ttt import run_ttt_verification, verify_policy_against_all_replies
from src.cli import main as cli_main
from src.games.connect_n import ConnectN
from src.strategies.mcts import MCTSAgent
from src.strategies.minimax import MinimaxAgent
from src.strategies.random_agent import RandomAgent


class AnalysisAndVerificationTests(unittest.TestCase):
    def test_matched_position_minimax_vs_alphabeta_across_all_games(self):
        cases = [
            {"label": "ttt_mid", "game": {"name": "tic_tac_toe", "size": 3, "connect": 3}, "moves": [[1, 1], [0, 0]], "depths": [7]},
            {"label": "gomoku_d3", "game": {"name": "gomoku", "size": 15, "connect": 5}, "moves": [[7, 7], [7, 8], [8, 7], [6, 8]], "depths": [3], "max_candidates": 6},
            {"label": "xiangqi_d3", "game": {"name": "xiangqi"}, "moves": [[9, 1, 7, 2], [2, 1, 2, 4]], "depths": [3], "max_candidates": 6},
        ]
        rows, paired = evaluate_minimax_cases(cases=cases, seed=42, repeats=1)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(paired), 3)
        for item in paired:
            self.assertLess(item["alphabeta_nodes"], item["minimax_nodes"])
            self.assertGreater(item["alphabeta_cutoffs"], 0)
            self.assertGreater(item["node_reduction_pct"], 0.0)

    def test_mcts_and_minimax_never_lose_on_3x3_and_random_counterexample_captured(self):
        game = ConnectN("tic_tac_toe", 3, 3)

        mm_res = verify_policy_against_all_replies(MinimaxAgent(game), {"depth": 9}, seed=42, game=game)
        self.assertTrue(mm_res["never_loses"])
        self.assertEqual(mm_res["total_terminal_losses"], 0)
        self.assertIsNone(mm_res["counterexample"])

        mcts_heur = verify_policy_against_all_replies(
            MCTSAgent(game, c=1.4, rollout_policy="heuristic"),
            {"iterations": 100},
            seed=42,
            game=game,
        )
        self.assertTrue(mcts_heur["never_loses"])
        self.assertEqual(mcts_heur["total_terminal_losses"], 0)

        mcts_rand_1000 = verify_policy_against_all_replies(
            MCTSAgent(game, rollout_policy="random"),
            {"iterations": 1000},
            seed=42,
            game=game,
        )
        self.assertTrue(mcts_rand_1000["never_loses"])
        self.assertEqual(mcts_rand_1000["total_terminal_losses"], 0)

        # RandomAgent must lose against an optimal adversary and produce a concrete counterexample
        rand_res = verify_policy_against_all_replies(RandomAgent(game), {}, seed=42, game=game)
        self.assertFalse(rand_res["never_loses"])
        self.assertGreater(rand_res["total_terminal_losses"], 0)
        self.assertIsNotNone(rand_res["counterexample"])
        # Replay counterexample to confirm it reaches a genuine loss for bot_side
        ce = rand_res["counterexample"]
        st = game.initial_state()
        for mv in ce["moves"]:
            st = game.apply_move(st, mv)
        bot_sign = 1 if ce["bot_side"] == "X" else -1
        self.assertEqual(game.outcome(st), -bot_sign)

    def test_cli_compare_minimax_and_verify_ttt_export_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cases.json"
            cfg_path.write_text(
                json.dumps({
                    "seed": 42,
                    "repeats": 1,
                    "cases": [
                        {"label": "ttt_ply4", "game": {"name": "tic_tac_toe", "size": 3, "connect": 3}, "moves": [[1, 1], [0, 0], [0, 2], [2, 0]], "depths": [5]}
                    ],
                }),
                encoding="utf-8",
            )
            rc1 = cli_main(["compare-minimax", str(cfg_path), "--output", tmp])
            self.assertEqual(rc1, 0)
            mm_dirs = list(Path(tmp).glob("minimax-*"))
            self.assertEqual(len(mm_dirs), 1)
            self.assertTrue((mm_dirs[0] / "paired_summary.csv").is_file())
            self.assertTrue((mm_dirs[0] / "ieee_minimax_table.tex").is_file())

            rc2 = cli_main(["verify-ttt", "--iterations", "300", "--rollout", "heuristic", "--output", tmp])
            self.assertEqual(rc2, 0)
            ver_dirs = list(Path(tmp).glob("verify-ttt-*"))
            self.assertEqual(len(ver_dirs), 1)
            self.assertTrue((ver_dirs[0] / "verification.csv").is_file())
            self.assertTrue((ver_dirs[0] / "ieee_ttt_verification.tex").is_file())
