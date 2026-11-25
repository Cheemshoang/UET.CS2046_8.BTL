import copy
import csv
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analysis.results import export_analysis, finish_summary, new_summary, record_result
from src.simulation.config import default_config
from src.simulation.experiment import run_experiment
from src.simulation.sweep import load_sweep, run_sweep


class SweepTests(unittest.TestCase):
    def test_standard_matrix_and_pilot_sizes_and_common_seed_schedule(self):
        for path in ("configs/uct-sweep.json", "configs/gomoku-uct-sweep.json"):
            full, player = load_sweep(path)
            pilot, _ = load_sweep(path, pilot=True)
            self.assertEqual(player, 1)
            self.assertEqual(len(full), 40)
            self.assertEqual(sum(c["games"] for c in full), 2000)
            self.assertEqual(sum(c["games"] for c in pilot), 80)
            self.assertEqual(len({c["seed"] for c in full}), 1)
            self.assertTrue(all(c["swap_sides"] for c in full))
            self.assertTrue(all(c["players"][0] == full[0]["players"][0] for c in full))

    def test_validation(self):
        spec = {"base_config": "base.json", "player": 1, "games": 2,
                "c": [1.4], "iterations": [10], "rollouts": ["random"]}
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "base.json").write_text(json.dumps(default_config("tic_tac_toe", "mcts")))
            for key, value in (("games", 3), ("player", True), ("player", 0), ("c", [1, 1]),
                               ("c", [float("inf")]), ("iterations", [True]),
                               ("rollouts", ["invalid"]), ("iterations", [])):
                invalid = copy.deepcopy(spec)
                invalid[key] = value
                (directory / "sweep.json").write_text(json.dumps(invalid))
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    load_sweep(directory / "sweep.json")

    def test_swapped_identity_fault_denominator_and_legacy_timing(self):
        rows = new_summary(default_config("tic_tac_toe", "mcts"), 0)
        match = {"player_order": [1, 0], "result": 1, "reason": "normal", "moves": [
            {"player": 1, "elapsed_ms": 9, "think_ms": 2, "metrics": {"nodes": 12}},
            {"player": -1, "elapsed_ms": 3, "metrics": {"nodes": 8}}]}
        record_result(rows, match)
        record_result(rows, {**match, "reason": "technical_loss", "result": -1, "moves": []})
        record_result(rows, {**match, "result": 0, "moves": []})
        finish_summary(rows)
        self.assertEqual((rows[1]["wins"], rows[1]["draws"], rows[1]["losses"]), (1, 1, 0))
        self.assertEqual(rows[1]["win_rate"], 0.5)
        self.assertEqual(rows[1]["error_games"], 1)
        self.assertEqual(rows[1]["technical_losses"], 1)
        self.assertEqual(rows[1]["mean_think_ms"], 2)
        self.assertEqual(rows[0]["mean_think_ms"], 3)
        self.assertEqual(rows[1]["nodes"], 12)
        empty = new_summary(default_config("tic_tac_toe", "mcts"), 1)
        record_result(empty, {**match, "reason": "technical_loss", "moves": []})
        finish_summary(empty)
        self.assertIsNone(empty[1]["win_rate"])
        self.assertIsNone(empty[1]["mean_think_ms"])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "install the analysis extra for figures")
    def test_streaming_all_games_sampled_replays_and_offline_charts(self):
        config = default_config("tic_tac_toe", "mcts")
        config["games"] = 4
        config["players"][1]["params"]["rollout"] = "random"
        def fake_match(config, index):
            order = [0, 1] if index % 2 == 0 else [1, 0]
            return {"game": config["game"], "seed": config["seed"] + index,
                    "players": [config["players"][i] for i in order], "player_order": order,
                    "result": 0, "reason": "normal", "moves": []}
        with tempfile.TemporaryDirectory() as folder, patch("src.simulation.experiment.play_match", fake_match):
            report = run_experiment([config, copy.deepcopy(config)], folder, sweep_player=1)
            directory = report.parent
            log = [json.loads(line) for line in (directory / "games.jsonl").read_text().splitlines()]
            self.assertEqual(len(log), 8)
            self.assertEqual([m["seed"] for m in log[:4]], [m["seed"] for m in log[4:]])
            self.assertEqual([m["player_order"] for m in log[:2]], [[0, 1], [1, 0]])
            with (directory / "summary.csv").open(newline="") as source:
                self.assertEqual(len(list(csv.DictReader(source))), 8)
            with (directory / "sweep-summary.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(row["normal_games"] == "4" for row in rows))
            page = report.read_text(encoding="utf-8")
            data = json.loads(re.search(r'<script id="report-data" type="application/json">(.*?)</script>', page, re.S)[1])
            self.assertEqual(len(data["matches"]), 4)
            self.assertEqual(data["metadata"]["game_totals"]["tic_tac_toe"]["games"], 8)
            self.assertTrue(data["metadata"]["replay_sampled"])
            self.assertIn('<section class="analysis-report">', page)
            self.assertIn("<svg", page)
            self.assertNotIn("fetch(", page)
            self.assertEqual(len(list((directory / "figures").glob("*.png"))), 1)
            self.assertEqual(len(list((directory / "figures").glob("*.svg"))), 1)

    def test_pilot_estimate_uses_requested_game_count(self):
        spec = {"base_config": "base.json", "player": 1, "games": 10,
                "c": [1.4], "iterations": [10], "rollouts": ["random"]}
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "base.json").write_text(json.dumps(default_config("tic_tac_toe", "mcts")))
            (directory / "sweep.json").write_text(json.dumps(spec))
            with patch("src.simulation.experiment.run_experiment") as runner:
                run_sweep(directory / "sweep.json", folder, pilot=True)
                configs = runner.call_args.args[0]
                self.assertEqual(configs[0]["games"], 2)
                self.assertEqual(runner.call_args.kwargs["pilot_full_games"], 10)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "install the analysis extra for figures")
    def test_failed_high_budget_remains_visible_on_chart_and_has_no_rate(self):
        config = default_config("tic_tac_toe", "mcts")
        rows = []
        for configuration, iterations in enumerate((100, 5000)):
            config["players"][1]["budget"]["iterations"] = iterations
            pair = new_summary(config, configuration)
            record_result(pair, {"player_order": [0, 1], "result": 1, "moves": [],
                                 "reason": "normal" if configuration == 0 else "technical_loss"})
            rows.extend(pair)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            export_analysis(directory, rows, 1)
            svg = next((directory / "figures").glob("*.svg")).read_text(encoding="utf-8")
            self.assertIn("<!-- 5000 -->", svg)
            self.assertIn("Missing points: no normal completed games.", svg)
            with (directory / "sweep-summary.csv").open(newline="") as source:
                summary = list(csv.DictReader(source))
            self.assertEqual(summary[-1]["win_rate"], "")
