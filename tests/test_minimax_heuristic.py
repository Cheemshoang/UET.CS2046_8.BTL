import random
import unittest

from src.contracts import State
from src.games.connect_n import ConnectN
from src.games.evaluation import candidates, winning_cells
from src.strategies.minimax import MinimaxAgent, WIN


class MinimaxHeuristicTests(unittest.TestCase):
    def test_winning_cells_matches_engine_including_gaps_and_edges(self):
        game = ConnectN("gomoku", 15, 5)
        for start in ((0, 0), (0, 14), (10, 10), (14, 0)):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(start[0] + k * dr, start[1] + k * dc) for k in range(5)]
                if not all(0 <= r < 15 and 0 <= c < 15 for r, c in cells):
                    continue
                for gap in range(5):
                    stones = sum(1 << (r * 15 + c) for k, (r, c) in enumerate(cells) if k != gap)
                    expected = sum(1 << i for i in range(225) if not stones & (1 << i)
                                   and game.bitboard_has_won(stones | (1 << i)))
                    self.assertEqual(winning_cells(game, stones, stones), expected)
                    r, c = cells[gap]
                    occupied = stones | (1 << (r * 15 + c))
                    self.assertFalse(winning_cells(game, stones, occupied) & (1 << (r * 15 + c)))

    def test_sparse_positions_match_engine_without_row_wrap(self):
        game = ConnectN("gomoku", 15, 5)
        rng = random.Random(42)
        for _ in range(40):
            cells = rng.sample(range(225), 60)
            own = sum(1 << i for i in cells[:30])
            occupied = own | sum(1 << i for i in cells[30:])
            if game.bitboard_has_won(own):
                continue
            expected = sum(1 << i for i in range(225) if not occupied & (1 << i)
                           and game.bitboard_has_won(own | (1 << i)))
            self.assertEqual(winning_cells(game, own, occupied), expected)

    def test_gomoku_preserves_fork_defenses_with_small_candidate_cap(self):
        game = ConnectN("gomoku", 15, 5)
        for side in (1, -1):
            board = [0] * 225
            for col in (5, 6, 7):
                board[7 * 15 + col] = -side
            board[8 * 15 + 6] = side
            state = State(tuple(board), side, (7, 7))
            self.assertEqual(set(candidates(game, state, limit=1)), {(7, 4), (7, 8)})
            for pruning in (False, True):
                decision = MinimaxAgent(game, max_candidates=1, alpha_beta=pruning).select_move(
                    state, game.legal_moves(state), {"depth": 2}, random.Random(42))
                self.assertIn(decision.move, ((7, 4), (7, 8)))

    def test_leaf_recognizes_unstoppable_four(self):
        game = ConnectN("gomoku", 15, 5)
        board = [0] * 225
        for col in (5, 6, 7):
            board[7 * 15 + col] = 1
        state = State(tuple(board), 1, (7, 7))
        decision = MinimaxAgent(game).select_move(
            state, game.legal_moves(state), {"depth": 1}, random.Random(42))
        self.assertIn(decision.move, ((7, 4), (7, 8)))
        self.assertTrue(all(c["score"] == WIN - 2 for c in decision.metrics["candidates"]))

    def test_tic_ordering_keeps_exact_root_scores_and_all_moves(self):
        game = ConnectN()
        # Opposite corners require a side move to avoid a fork.
        state = State((1, 0, 0, 0, -1, 0, 0, 0, 1), -1, (2, 2))
        results = []
        for ordering, pruning in ((False, False), (False, True), (True, True)):
            decision = MinimaxAgent(game, move_ordering=ordering, alpha_beta=pruning).select_move(
                state, game.legal_moves(state), {"depth": 6}, random.Random(42))
            self.assertIn(decision.move, ((0, 1), (1, 0), (1, 2), (2, 1)))
            results.append({tuple(c["move"]): c["score"] for c in decision.metrics["candidates"]})
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])
        self.assertEqual(set(results[0]), set(game.legal_moves(state)))
