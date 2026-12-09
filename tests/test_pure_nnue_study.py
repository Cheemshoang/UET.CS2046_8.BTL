import json
import unittest
from unittest.mock import patch

from scripts.render_pure_nnue_results import external_ratings, ratings, verified_followup
from scripts.run_pure_nnue_study import configurations
from scripts.run_heuristic_study import CONFIGS
from scripts.run_gomocup_study import RatedGomocupAgent, configurations_for
from src.contracts import Decision
from scripts.resume_paper_run import remaining_tasks
from scripts.run_xiangqi_elo_study import RatedFairyAgent, configurations as xiangqi_configurations


class PureNNUEStudyTests(unittest.TestCase):
    def test_primary_elo_uses_same_50_game_reference_for_every_player(self):
        estimates, archive, _ = external_ratings()
        self.assertEqual(sum(e["games"] for e in estimates.values()), 150)
        self.assertTrue(all(e["games"] == 50 for e in estimates.values()))
        self.assertEqual(estimates["Pure NNUE"]["elo"], 1268.)
        self.assertEqual(len(archive["cohorts"]), 4)
        sensitivity = archive["cohorts"][3]["players"][0]
        self.assertEqual((sensitivity["wins"], sensitivity["draws"], sensitivity["losses"]), (6, 0, 44))

    def test_xiangqi_reference_uses_exactly_100_games_and_fails_closed(self):
        probe = dict(min_elo=500, max_elo=2850, exe_path="example.exe", rank_base=1)
        configs = xiangqi_configurations(probe)
        self.assertEqual(sum(c["games"] for c in configs), 100)
        self.assertTrue(all(c["swap_sides"] for c in configs))
        self.assertEqual([c["players"][1]["params"]["target_elo"] for c in configs], [1500, 2000])
        self.assertTrue(all(c["players"][0]["budget"]["depth"] == 4 for c in configs))
        with self.assertRaises(ValueError):
            xiangqi_configurations({**probe, "max_elo": 1800})
        bot = RatedFairyAgent.__new__(RatedFairyAgent)
        with patch("scripts.evaluate_external_elo.FairyStockfishXiangqiAgent.select_move",
                   return_value=Decision(move=(0, 0), metrics={"fallback": True})), \
             patch.object(bot, "close") as close:
            with self.assertRaisesRegex(RuntimeError, "protocol failed"):
                bot.select_move(None, [], {}, None)
            close.assert_called_once()

    def test_resume_accepts_only_matching_successful_prefix(self):
        config = configurations("ttt")[0]
        match = dict(seed=config["seed"], game=config["game"], players=config["players"],
                     player_order=[0, 1], reason="normal")
        self.assertEqual(remaining_tasks([config], [match])[0][1], 1)
        for field, value in (("seed", 0), ("reason", "timeout"), ("player_order", [1, 0])):
            with self.assertRaises(ValueError):
                remaining_tasks([config], [{**match, field: value}])

    def test_upgrade_preserves_opponents_budgets_and_seed_schedules(self):
        for game in ("ttt", "gomoku"):
            old = json.loads((CONFIGS / f"h_neural_pairs_{game}.json").read_text())
            new = configurations(game)
            for a, b in zip(old, new):
                self.assertEqual(a["players"][0], b["players"][0])
                self.assertEqual(a["players"][1]["budget"], b["players"][1]["budget"])
                self.assertEqual((b["games"], b["swap_sides"]), (50, True))
                self.assertEqual(a["seed"], b["seed"])
                for k, v in a["players"][1]["params"].items():
                    if k != "eval_mode":
                        self.assertEqual(v, b["players"][1]["params"][k])

    def test_external_elo_uses_anchor_scale_and_reports_sweeps_as_bounds(self):
        self.assertEqual(ratings([(25, 50, 1268)])["elo"], 1268.)
        for points, direction in ((0, "upper"), (50, "lower")):
            estimate = ratings([(points, 50, 1268)])
            self.assertIsNone(estimate["elo"])
            self.assertEqual(estimate["direction"], direction)
            p = 1/(1+10**((1268-estimate["bound"])/400))
            self.assertAlmostEqual((p if points else 1-p)**50, .05, places=4)
        with self.assertRaises(ValueError):
            ratings([])

    def test_calibration_preserves_paper_budgets_and_rejects_external_fallback(self):
        anchor = dict(name="Example", exe_path="example.exe", official_elo=1268,
                      engine_name="Example", movetime_ms=200)
        configs = configurations_for([anchor, anchor])
        self.assertEqual(len(configs), 4)
        for c in configs:
            self.assertEqual((c["games"], c["swap_sides"]), (50, True))
        self.assertEqual(configs[1]["players"][0]["budget"]["iterations"], 5000)
        self.assertEqual(configs[2]["players"][0]["params"]["eval_mode"], "pure_nnue")
        bot = RatedGomocupAgent.__new__(RatedGomocupAgent)
        bot.engine_name = "Example"
        with patch("scripts.evaluate_external_elo.GomocupEngineAgent.select_move",
                   return_value=Decision(move=(0, 0), metrics={"fallback": True})), \
             patch.object(bot, "close") as close:
            with self.assertRaisesRegex(RuntimeError, "External engine failed"):
                bot.select_move(None, [], {}, None)
            close.assert_called_once()

    def test_renderer_refuses_unfinished_followup(self):
        with patch("scripts.render_pure_nnue_results.load", return_value=None):
            with self.assertRaisesRegex(ValueError, "Missing complete"):
                verified_followup("gomoku", {})
