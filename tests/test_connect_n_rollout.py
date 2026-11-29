import random
import unittest

from src.games.connect_n import ConnectN
from src.strategies.connect_n_rollout import gomoku_move, tic_choices
from src.strategies.mcts import MCTSAgent


class RolloutPolicyTests(unittest.TestCase):
    def test_tic_fork_and_opposite_corner_trap(self):
        # X in opposite corners, O in the middle: O must play an edge.
        self.assertEqual(tic_choices(1 << 4, 1 | (1 << 8)), [1, 3, 5, 7])
        # X can threaten both diagonals of play by taking a free corner.
        self.assertEqual(tic_choices(1 | (1 << 8), 1 << 4), [2, 6])
        self.assertEqual(tic_choices(3, 24), [2])
        self.assertEqual(tic_choices(1 << 8, 3), [2])

    def test_gomoku_only_blocks_open_four_threat(self):
        game = ConnectN("gomoku", 15, 5)
        board = [0] * 225
        for col in (5, 6, 7):
            board[7*15 + col] = -1
        board[8*15 + 6] = 1
        nearby = {r*15+c for r in range(6, 10) for c in range(4, 9) if not board[r*15+c]}
        own, enemy = game.to_bitboards(board)
        for seed in range(20):
            i = gomoku_move(game, board, nearby, {1: own, -1: enemy}, 1, random.Random(seed))
            self.assertIn(divmod(i, 15), [(7, 4), (7, 8)])

    def test_edge_win_precedes_block_in_every_direction(self):
        game = ConnectN("gomoku", 15, 5)
        for row, col, dr, dc in ((0, 0, 0, 1), (0, 0, 1, 0),
                                 (0, 0, 1, 1), (0, 14, 1, -1)):
            for player in (1, -1):
                board = [0] * 225
                for k in range(4):
                    board[(row + k*dr)*15 + col + k*dc] = player
                    board[14*15 + k] = -player
                black, white = game.to_bitboards(board)
                win = (row + 4*dr)*15 + col + 4*dc
                block = 14*15 + 4
                self.assertEqual(gomoku_move(game, board, {win, block},
                                             {1: black, -1: white}, player, random.Random(1)), win)

    def test_private_rollout_matches_engine_at_cutoff_and_terminal(self):
        for game in (ConnectN(), ConnectN("gomoku", 15, 5)):
            initial = game.apply_move(game.initial_state(), (game.size//2, game.size//2))
            for limit in (1, 5, 225):
                agent = MCTSAgent(game, rollout_policy="heuristic", max_rollout_steps=limit)
                for seed in (0, 1):
                    rng = random.Random(seed)
                    state = initial
                    for _ in range(limit):
                        legal = game.legal_moves(state)
                        own, enemy = game.to_bitboards(state.board)
                        stones = {1: own, -1: enemy}
                        p = state.to_move
                        if game.size == 3:
                            i = rng.choice(tic_choices(stones[p], stones[-p]))
                        else:
                            nearby = {r*15+c for r,c in legal if any(
                                state.board[y*15+x] for y in range(max(0,r-1),min(15,r+2))
                                for x in range(max(0,c-1),min(15,c+2)))}
                            i = gomoku_move(game, state.board, nearby, stones, p, rng)
                        state = game.apply_move(state, divmod(i, game.size))
                        outcome = game.outcome(state)
                        if outcome is not None:
                            break
                    expected = agent._truncated_value(state) if outcome is None else outcome
                    self.assertEqual(agent._rollout(initial, random.Random(seed)), expected)
