import random
import unittest

from src.analysis.benchmark_rollout import ReferenceMCTS
from src.games.connect_n import ConnectN
from src.strategies.mcts import MCTSAgent


class RolloutTests(unittest.TestCase):
    def test_fast_rollout_matches_reference_across_reachable_states(self):
        for game in (ConnectN(), ConnectN("gomoku", 15, 5)):
            reference = ReferenceMCTS(game)
            state = game.initial_state()
            history_rng = random.Random(91)
            for _ in range(game.size * game.size):
                for seed in range(5):
                    before = state.board
                    self.assertEqual(game.random_rollout(state, random.Random(seed)),
                                     reference._rollout(state, random.Random(seed)))
                    self.assertEqual(state.board, before)
                if game.outcome(state) is not None:
                    break
                state = game.apply_move(state, history_rng.choice(game.legal_moves(state)))

    def test_complete_decisions_and_rng_stream_are_unchanged(self):
        for game in (ConnectN(), ConnectN("gomoku", 15, 5)):
            state = game.initial_state()
            for seed in range(3):
                fast_rng, ref_rng = random.Random(seed), random.Random(seed)
                fast = MCTSAgent(game).select_move(state, game.legal_moves(state), {"iterations": 100}, fast_rng)
                reference = ReferenceMCTS(game).select_move(state, game.legal_moves(state), {"iterations": 100}, ref_rng)
                self.assertEqual(fast, reference)
                self.assertEqual(fast_rng.getstate(), ref_rng.getstate())
