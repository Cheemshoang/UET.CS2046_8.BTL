import random
import unittest

from src.contracts import State
from src.games.xiangqi import GENERAL, HORSE, ROOK, SOLDIER, Xiangqi
from src.games.xiangqi_eval import candidates, evaluate, rollout_move_from_legal
from src.strategies.minimax import MinimaxAgent


class XiangqiHeuristicTests(unittest.TestCase):
    def test_opening_develops_horses_instead_of_sacrificing_cannons(self):
        game = Xiangqi()
        for side, moves in ((1, {(9, 1, 7, 2), (9, 7, 7, 6)}),
                            (-1, {(0, 1, 2, 2), (0, 7, 2, 6)})):
            state = State(game.initial_state().board, side)
            before = state.board
            legal = game.legal_moves(state)
            self.assertIn(candidates(game, state, 1)[0], moves)
            for seed in range(3):
                self.assertIn(rollout_move_from_legal(game, state, legal, random.Random(seed)), moves)
            bot = MinimaxAgent(game)
            decision = bot.select_move(state, legal, {"depth": 2}, random.Random(42))
            self.assertIn(decision.move, moves)
            self.assertEqual(state.board, before)

    def test_central_development_is_symmetric(self):
        game = Xiangqi()
        state = game.initial_state()
        moved = game.apply_move(state, (9, 1, 7, 2))
        mirrored = State(tuple(-p for p in reversed(moved.board)), -moved.to_move)
        self.assertEqual(evaluate(game, moved), evaluate(game, mirrored))
        self.assertGreater(-evaluate(game, moved), evaluate(game, state))

    def test_all_check_evasions_survive_candidate_limit(self):
        game = Xiangqi()
        board = [0] * 90
        board[9 * 9 + 4] = GENERAL
        board[0 * 9 + 3] = -GENERAL
        board[5 * 9 + 4] = -ROOK
        board[8 * 9] = ROOK
        state = State(tuple(board), 1)
        legal = game.legal_moves(state)
        self.assertTrue(game.is_in_check(state.board, 1))
        self.assertGreater(len(legal), 1)
        self.assertEqual(set(candidates(game, state, 1)), set(legal))

    def test_quiet_mate_precedes_material(self):
        game = Xiangqi()
        board = [0] * 90
        board[9 * 9 + 4] = GENERAL
        board[0 * 9 + 3] = -GENERAL
        board[1 * 9] = ROOK
        board[2 * 9 + 4] = ROOK
        state = State(tuple(board), 1)
        legal = game.legal_moves(state)
        wins = {m for m in legal if game.outcome(game.apply_move(state, m)) == 1}
        self.assertTrue(wins)
        self.assertTrue(any(not board[m[2] * 9 + m[3]] for m in wins))
        self.assertEqual(set(candidates(game, state, 1)), wins)
        self.assertIn(rollout_move_from_legal(game, state, legal, random.Random(42)), wins)

    def test_pruning_keeps_all_root_scores(self):
        game = Xiangqi()
        board = [0] * 90
        board[9 * 9 + 4] = GENERAL
        board[0 * 9 + 3] = -GENERAL
        board[5 * 9 + 4] = SOLDIER
        board[7 * 9 + 2] = HORSE
        board[2 * 9 + 6] = -HORSE
        state = State(tuple(board), 1)
        results = []
        for enabled in (False, True):
            decision = MinimaxAgent(game, alpha_beta=enabled, max_candidates=4).select_move(
                state, game.legal_moves(state), {"depth": 3}, random.Random(42))
            results.append({tuple(c["move"]): c["score"] for c in decision.metrics["candidates"]})
        self.assertEqual(results[0], results[1])
