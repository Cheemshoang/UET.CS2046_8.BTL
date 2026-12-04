import copy
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.run_bounded_experiment import run_command
from scripts.summarize_paper_run import select_params, summarize
from src.games.connect_n import ConnectN


class PaperStatisticsTests(unittest.TestCase):
    def fixture(self):
        players = [{"name": label, "strategy": "src.strategies.random_agent:RandomAgent",
                    "params": {}, "budget": {}} for label in ("A", "B")]
        config = {"game": {"name": "tic_tac_toe", "size": 3, "connect": 3},
                  "players": players, "games": 2, "seed": 42, "swap_sides": True}
        matches = []
        for index in range(2):
            order = [0, 1] if index == 0 else [1, 0]
            game, state = ConnectN(), ConnectN().initial_state()
            moves = []
            for move in ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)):
                moves.append({"player": state.to_move, "move": move,
                              "think_ms": 2.0, "metrics": {}})
                state = game.apply_move(state, move)
            matches.append({"game": config["game"], "players": [players[i] for i in order],
                            "player_order": order, "seed": 42 + index, "moves": moves,
                            "result": 1, "reason": "normal", "final_board": list(state.board)})
        return config, matches

    def test_side_swap_maps_identity_and_replays_all_moves(self):
        config, matches = self.fixture()
        result = summarize(config, matches)
        for player in result["players"]:
            self.assertEqual((player["wins"], player["losses"], player["score_rate"]), (1, 1, 0.5))
            self.assertEqual((player["first_games"], player["second_games"]), (1, 1))
            self.assertEqual(player["by_side"]["first"]["wins"], 1)
            self.assertEqual(player["by_side"]["second"]["losses"], 1)
        matches[0]["result"] = -1
        with self.assertRaisesRegex(ValueError, "terminal outcome"):
            summarize(config, matches)

    def test_technical_loss_is_not_a_gameplay_loss(self):
        config, matches = self.fixture()
        matches[0]["reason"] = "technical_loss"
        result = summarize(config, matches)
        self.assertEqual(result["technical_games"], 1)
        self.assertEqual(result["players"][1]["technical_losses"], 1)
        self.assertEqual(result["players"][1]["normal_games"], 1)
        self.assertEqual(result["players"][1]["losses"], 0)

    def test_root_revisit_diagnostic_distinguishes_expansion_only(self):
        config, matches = self.fixture()
        matches[0]["moves"][0]["metrics"] = {
            "iterations": 2, "candidates": [{"visits": 1}, {"visits": 1}]}
        matches[1]["moves"][1]["metrics"] = {
            "iterations": 3, "candidates": [{"visits": 2}, {"visits": 1}]}
        result = summarize(config, matches)
        self.assertEqual(result["players"][0]["mcts_decisions"], 2)
        self.assertEqual(result["players"][0]["root_revisit_decisions"], 1)

    def test_selection_ties_prefer_lower_budget_then_nearest_c(self):
        def cohort(c, iterations, score=0.5):
            return {"technical_games": 0,
                    "players": [{}, {"normal_games": 50, "score_rate": score}],
                    "config": {"players": [{}, {"params": {"c": c}, "budget": {"iterations": iterations}}]}}
        options = [cohort(1.4, 5000), cohort(1.0, 1000), cohort(1.4, 1000)]
        self.assertIs(select_params(options), options[2])
        invalid = copy.deepcopy(options[2]);invalid["technical_games"] = 1
        self.assertIs(select_params([options[1], invalid]), options[1])

    def test_wall_clock_limit_stops_a_running_command(self):
        with tempfile.TemporaryDirectory() as folder:
            result = run_command([sys.executable, "-c", "import time; time.sleep(10)"],
                                 Path(folder) / "command.log", 0.2, folder)
            self.assertEqual(result["exit_code"], 124)
            self.assertLess(result["wall_seconds"], 5)


if __name__ == "__main__":
    unittest.main()
