import random
import unittest

from src.contracts import State
from src.games.connect_n import ConnectN
from src.games.evaluation import heuristic_move
from src.strategies.mcts import MCTSAgent


class HeuristicTests(unittest.TestCase):
    def test_takes_wins_before_blocks_for_both_games_and_sides(self):
        for game in (ConnectN(), ConnectN("gomoku", 15, 5)):
            for side in (1, -1):
                board = [0] * (game.size * game.size)
                for col in range(game.connect - 1):
                    board[col] = side
                    board[game.size + col] = -side
                self.assertEqual(heuristic_move(game, board, side, random.Random(1)), (0, game.connect - 1))
                board[:game.connect - 1] = [0] * (game.connect - 1)
                self.assertEqual(heuristic_move(game, board, side, random.Random(1)), (1, game.connect - 1))

    def test_rollout_terminates_and_search_remains_seeded_and_unpruned(self):
        for game in (ConnectN(), ConnectN("gomoku", 15, 5)):
            state = game.initial_state()
            bot = MCTSAgent(game, rollout="heuristic")
            first = bot.select_move(state, game.legal_moves(state), {"iterations": 10}, random.Random(7))
            self.assertEqual(first, bot.select_move(state, game.legal_moves(state), {"iterations": 10}, random.Random(7)))
            self.assertEqual(len(first.metrics["candidates"]), min(10, game.size ** 2))
            self.assertEqual(first.metrics["rollout"], "heuristic")
            self.assertIn(first.move, game.legal_moves(state))
            self.assertEqual(state, game.initial_state())
        game = ConnectN()
        draw = State((1, -1, 1, 1, -1, -1, -1, 1, 0), 1, (2, 1))
        self.assertEqual(game.heuristic_rollout(draw, random.Random(1)), 0)
        with self.assertRaises(ValueError):
            MCTSAgent(game, rollout="unknown")
