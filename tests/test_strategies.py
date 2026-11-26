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

    def test_minimax_vs_alphabeta_exact_root_value_and_strictly_fewer_nodes(self):
        for game, depth in ((ConnectN(), 6), (ConnectN("gomoku", 15, 5), 3)):
            state = game.initial_state()
            if game.name == "gomoku":
                for mv in ((7, 7), (7, 8), (8, 7), (6, 8)):
                    state = game.apply_move(state, mv)
            legal = game.legal_moves(state)
            pure_mm = MinimaxAgent(game, max_candidates=6, alpha_beta=False, move_ordering=True)
            ab_mm = MinimaxAgent(game, max_candidates=6, alpha_beta=True, move_ordering=True)

            d_pure = pure_mm.select_move(state, legal, {"depth": depth}, random.Random(42))
            d_ab = ab_mm.select_move(state, legal, {"depth": depth}, random.Random(42))

            best_pure = max(c["score"] for c in d_pure.metrics["candidates"])
            best_ab = max(c["score"] for c in d_ab.metrics["candidates"])
            self.assertEqual(best_pure, best_ab)
            self.assertEqual(d_pure.move, d_ab.move)
            self.assertEqual(d_pure.metrics["cutoffs"], 0)
            self.assertGreater(d_ab.metrics["cutoffs"], 0)
            self.assertLess(d_ab.metrics["nodes"], d_pure.metrics["nodes"])

    def test_transposition_table_and_iterative_deepening(self):
        game = ConnectN("gomoku", 15, 5)
        state = game.initial_state()
        for mv in ((7, 7), (7, 8), (8, 8), (6, 6)):
            state = game.apply_move(state, mv)
        bot = MinimaxAgent(game, max_candidates=6, alpha_beta=True, use_tt=True, iterative_deepening=True)
        d1 = bot.select_move(state, game.legal_moves(state), {"depth": 3, "timeout_seconds": 10}, random.Random(7))
        d2 = bot.select_move(state, game.legal_moves(state), {"depth": 3, "timeout_seconds": 10}, random.Random(7))
        self.assertEqual(d1, d2)
        self.assertEqual(d1.metrics["depth"], 3)
        self.assertIn(d1.move, game.legal_moves(state))

        # Iterative deepening stops early inside search() when timeout_seconds is tiny
        early = bot.select_move(state, game.legal_moves(state), {"depth": 10, "timeout_seconds": 0.001}, random.Random(7))
        self.assertIn(early.move, game.legal_moves(state))
        self.assertGreaterEqual(early.metrics["depth"], 1)
        self.assertLess(early.metrics["depth"], 10)

    def test_gapped_pattern_open_ends_distinguishes_blocked_from_open(self):
        from src.games.evaluation import DEAD_THREE, LIVE_THREE, point_score
        game = ConnectN("gomoku", 15, 5)
        # Blocked on left: O at (7, 2), X at (7, 3), (7, 4), gap at (7, 5), move at (7, 6), open at (7, 7)
        blocked_board = [0] * 225
        blocked_board[7 * 15 + 2] = -1
        blocked_board[7 * 15 + 3] = 1
        blocked_board[7 * 15 + 4] = 1

        # Open on both ends: empty at (7, 2), X at (7, 3), (7, 4), gap at (7, 5), move at (7, 6), open at (7, 7)
        open_board = [0] * 225
        open_board[7 * 15 + 3] = 1
        open_board[7 * 15 + 4] = 1

        s_blocked = point_score(game, tuple(blocked_board), (7, 6), 1)
        s_open = point_score(game, tuple(open_board), (7, 6), 1)
        self.assertLess(s_blocked, LIVE_THREE * 3 // 4)
        self.assertGreaterEqual(s_open, LIVE_THREE * 3 // 4)
        self.assertGreater(s_open, s_blocked + DEAD_THREE)
