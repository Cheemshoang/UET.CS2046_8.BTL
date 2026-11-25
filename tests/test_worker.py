import multiprocessing
import random
import unittest
from unittest.mock import patch

from src.games.connect_n import ConnectN
from src.simulation.config import default_config
from src.simulation.match import play_match
from src.simulation.worker import BotWorker


class WorkerTests(unittest.TestCase):
    def test_ready_separates_startup_and_graceful_close(self):
        game = ConnectN()
        player = {"strategy": "tests.fixtures.bots:SlowInit", "budget": {"timeout_seconds": 0.1}}
        worker = BotWorker(game, player)
        try:
            self.assertGreaterEqual(worker.startup_ms, 190)
            decision, think_ms = worker.decide(game.initial_state(), game.legal_moves(game.initial_state()), 42)
            self.assertEqual(decision.move, (0, 0))
            self.assertGreaterEqual(think_ms, 0)
        finally:
            self.assertEqual(worker.close(), 0)
        self.assertEqual(multiprocessing.active_children(), [])

    def test_init_faults_on_either_side_are_recorded(self):
        for side in (0, 1):
            config = default_config("tic_tac_toe")
            config["players"][side].update(strategy="tests.fixtures.bots:InitCrash", params={})
            match = play_match(config, 0)
            self.assertEqual(match["reason"], "technical_loss")
            self.assertEqual(match["result"], -1 if side == 0 else 1)
            self.assertIn("fixture init crash", match["error"])
            self.assertEqual(match["moves"], [])
        self.assertEqual(multiprocessing.active_children(), [])

    def test_initialization_deadline_cleans_up(self):
        config = default_config("tic_tac_toe")
        config["players"][0].update(strategy="tests.fixtures.bots:HungInit", params={})
        with patch.object(BotWorker, "STARTUP_TIMEOUT", 0.1):
            match = play_match(config, 0)
        self.assertIn("startup limit", match["error"])
        self.assertEqual(multiprocessing.active_children(), [])

    def test_recorded_think_time_is_within_elapsed(self):
        config = default_config("tic_tac_toe")
        for player in config["players"]:
            player.update(strategy="tests.fixtures.bots:FirstMove", params={})
        match = play_match(config, 0)
        self.assertEqual(match["reason"], "normal")
        self.assertTrue(all(value >= 0 for value in match["worker_startup_ms"]))
        for move in match["moves"]:
            self.assertGreaterEqual(move["think_ms"], 0)
            self.assertLessEqual(move["think_ms"], move["elapsed_ms"] + 0.001)
