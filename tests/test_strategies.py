import random
import unittest

from src.contracts import State
from src.games.connect_n import ConnectN
from src.strategies.minimax import MinimaxAgent


class StrategyTests(unittest.TestCase):
    def test_full_depth_never_loses_against_any_3x3_reply(self):
        game = ConnectN()
        bot = MinimaxAgent(game)
        for side in (1, -1):
            visited = set()

            def verify(state):
                if state in visited:
                    return
                visited.add(state)
                outcome = game.outcome(state)
                if outcome is not None:
                    self.assertNotEqual(outcome, -side)
                    return
                legal = game.legal_moves(state)
                if state.to_move == side:
                    before = state.board
                    decision = bot.select_move(state, legal, {}, random.Random(42))
                    self.assertIn(decision.move, legal)
                    self.assertEqual(before, state.board)
                    verify(game.apply_move(state, decision.move))
                else:
                    for move in legal:
                        verify(game.apply_move(state, move))

            verify(game.initial_state())

    def test_gomoku_takes_win_and_blocks_for_either_side(self):
        game = ConnectN("gomoku", 15, 5)
        bot = MinimaxAgent(game)
        for side in (1, -1):
            for attacking in (True, False):
                board = [0] * 225
                stone = side if attacking else -side
                board[7 * 15 + 2] = -stone
                for col in range(3, 7):
                    board[7 * 15 + col] = stone
                state = State(tuple(board), side, (7, 6))
                decision = bot.select_move(state, game.legal_moves(state), {"depth": 2}, random.Random(42))
                self.assertEqual(decision.move, (7, 7))

    def test_seeded_decision_and_search_metrics(self):
        game = ConnectN()
        state = game.initial_state()
        bot = MinimaxAgent(game)
        first = bot.select_move(state, game.legal_moves(state), {}, random.Random(13))
        self.assertEqual(first, bot.select_move(state, game.legal_moves(state), {}, random.Random(13)))
        self.assertGreater(first.metrics["nodes"], 0)
        self.assertGreater(first.metrics["cutoffs"], 0)
        self.assertEqual(first.metrics["depth"], 9)
        self.assertEqual(len(first.metrics["candidates"]), 9)
