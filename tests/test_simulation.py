import copy
import multiprocessing
import unittest

from src.games.connect_n import ConnectN
from src.simulation.config import default_config, validate_config
from src.simulation.match import play_match


class SimulationTests(unittest.TestCase):
    def test_minimax_vs_mcts_both_sides_and_replay(self):
        config = default_config("tic_tac_toe", "mcts")
        for index in (0, 1):
            match = play_match(config, index)
            self.assertEqual(match["reason"], "normal")
            self.assertNotEqual(match["result"], -1 if index == 0 else 1)
            game = ConnectN()
            state = game.initial_state()
            for turn in match["moves"]:
                state = game.apply_move(state, turn["move"])
                if "iterations" in turn["metrics"]:
                    self.assertEqual(turn["metrics"]["iterations"], 1000)
            self.assertEqual(game.outcome(state), match["result"])
            self.assertEqual(list(state.board), list(match["final_board"]))

    def test_minimax_draw_log_replay_and_swapped_sides(self):
        config = default_config("tic_tac_toe")
        first = play_match(config, 0)
        second = play_match(config, 1)
        self.assertEqual(first["result"], 0)
        self.assertEqual(second["result"], 0)
        self.assertEqual(second["player_order"], [1, 0])
        game = ConnectN()
        state = game.initial_state()
        for turn in first["moves"]:
            self.assertEqual(turn["player"], state.to_move)
            state = game.apply_move(state, turn["move"])
        self.assertEqual(tuple(first["final_board"]), state.board)

    def test_bot_faults_are_technical_losses_and_cleanup_workers(self):
        for name in ("IllegalMove", "Crash", "Slow", "BadMetrics", "WrongMetrics", "WrongCandidates"):
            with self.subTest(bot=name):
                config = default_config("tic_tac_toe")
                config["players"][0].update(strategy=f"tests.fixtures.bots:{name}", params={}, budget={"timeout_seconds": 1})
                result = play_match(config, 0)
                self.assertEqual(result["result"], -1)
                self.assertEqual(result["reason"], "technical_loss")
                self.assertTrue(result["error"])
                if name == "Slow":
                    self.assertIn("TimeoutError", result["error"])
        self.assertEqual(multiprocessing.active_children(), [])

    def test_invalid_config_is_rejected(self):
        config = default_config("tic_tac_toe")
        changes = [("games", 0), ("games", True), ("swap_sides", "yes"), ("seed", 1.5), ("players", [])]
        for key, value in changes:
            bad = copy.deepcopy(config)
            bad[key] = value
            with self.assertRaises(ValueError):
                validate_config(bad)
        for seconds in (-1, 0, float("nan"), float("inf"), True):
            bad = copy.deepcopy(config)
            bad["players"][0]["budget"]["timeout_seconds"] = seconds
            with self.assertRaises(ValueError):
                validate_config(bad)
        for iterations in (-1, 0, True, 1.5, 1_000_001):
            bad = default_config("tic_tac_toe", "mcts")
            bad["players"][1]["budget"]["iterations"] = iterations
            with self.assertRaises(ValueError):
                validate_config(bad)

    def test_sweep_config_loading_and_think_ms_recorded(self):
        from src.simulation.config import load_configs
        for sweep_file in (
            "configs/sweeps/minimax_vs_alphabeta.json",
            "configs/sweeps/mcts_c_iterations_ttt.json",
            "configs/sweeps/mcts_c_iterations_gomoku.json",
            "configs/sweeps/rollout_random_vs_heuristic.json",
            "configs/sweeps/uct_variants_bonus.json",
            "configs/sweeps/xiangqi_benchmark.json",
        ):
            configs = load_configs(sweep_file)
            if sweep_file.endswith("xiangqi_benchmark.json"):
                self.assertEqual(len(configs), 1)
            else:
                self.assertGreater(len(configs), 1)
            for cfg in configs:
                self.assertGreaterEqual(cfg["games"], 50)
                self.assertTrue(cfg["swap_sides"])

        rollout_cfgs = load_configs("configs/sweeps/rollout_random_vs_heuristic.json")
        self.assertEqual(len(rollout_cfgs), 4)
        for cfg in rollout_cfgs:
            self.assertEqual(cfg["players"][0]["budget"]["iterations"], cfg["players"][1]["budget"]["iterations"])

        ttt_sweep = load_configs("configs/sweeps/mcts_c_iterations_ttt.json")
        self.assertEqual(len(ttt_sweep), 24)
        self.assertEqual(len({cfg["players"][1]["name"] for cfg in ttt_sweep}), 24)

        match = play_match(default_config("tic_tac_toe"), 0)
        for turn in match["moves"]:
            self.assertIn("think_ms", turn)
            self.assertIn("elapsed_ms", turn)
            self.assertGreaterEqual(turn["think_ms"], 0.0)
