import math
import random
import unittest

from src.contracts import State
from src.games.connect_n import ConnectN
from src.strategies.mcts import MCTSAgent, UCT_VARIANTS, _Node, uct_score


class MCTSTests(unittest.TestCase):
    def test_only_three_policies_are_available(self):
        self.assertEqual(UCT_VARIANTS, ("standard", "no_sqrt", "no_log"))
        for variant in ("ucb1_tuned", "progressive_bias", "puct", "unknown"):
            with self.subTest(variant=variant):
                with self.assertRaises(ValueError):
                    MCTSAgent(ConnectN(), uct_variant=variant)
                with self.assertRaises(ValueError):
                    uct_score(0, 0, 0, 1.4, variant=variant)

    def test_uct_matches_pdf_and_prioritizes_unvisited(self):
        expected = 7 / 10 + 1.41 * math.sqrt(math.log(21) / 10)
        self.assertAlmostEqual(uct_score(7, 10, 21, 1.41), expected)
        self.assertGreater(uct_score(0, 1, 21, 1.41), expected)
        self.assertEqual(uct_score(0, 0, 0, 1.41), math.inf)
        self.assertEqual(uct_score(7, 10, 21, 0), 0.7)

    def test_rewards_use_each_nodes_player_perspective(self):
        game = ConnectN()
        for player in (1, -1):
            node = _Node(game.initial_state(), player, [])
            node.record(player)
            self.assertEqual((node.visits, node.wins), (1, 1))
            node.record(-player)
            self.assertEqual((node.visits, node.wins), (2, 1))
            node.record(0)
            self.assertEqual((node.visits, node.wins), (3, 1.5))

    def test_budget_visit_conservation_seed_and_final_selection(self):
        game = ConnectN()
        state = game.initial_state()
        legal = game.legal_moves(state)
        bot = MCTSAgent(game)
        for iterations in (1, 9, 200):
            first = bot.select_move(state, legal, {"iterations": iterations}, random.Random(42))
            second = bot.select_move(state, legal, {"iterations": iterations}, random.Random(42))
            self.assertEqual(first, second)
            self.assertEqual(state, game.initial_state())
            self.assertEqual(legal, game.legal_moves(state))
            self.assertIn(first.move, legal)
            metrics = first.metrics
            self.assertEqual(metrics["iterations"], iterations)
            self.assertLessEqual(metrics["nodes"], iterations + 1)
            self.assertEqual(sum(c["visits"] for c in metrics["candidates"]), iterations)
            most_visited = min(metrics["candidates"], key=lambda c: (-c["visits"], c["move"]))
            self.assertEqual(first.move, most_visited["move"])
            for candidate in metrics["candidates"]:
                self.assertGreater(candidate["visits"], 0)
                self.assertGreaterEqual(candidate["wins"], 0)
                self.assertLessEqual(candidate["wins"], candidate["visits"])
                self.assertEqual(candidate["score"], candidate["wins"] / candidate["visits"])
            if iterations >= 9:
                self.assertEqual({c["move"] for c in metrics["candidates"]}, set(legal))

    def test_finds_immediate_3x3_win_for_either_player(self):
        game = ConnectN()
        for player in (1, -1):
            board = (player, player, 0, -player, -player, 0, 0, 0, 0)
            state = State(board, player, (1, 1))
            decision = MCTSAgent(game).select_move(state, game.legal_moves(state),
                                                   {"iterations": 500}, random.Random(42))
            self.assertEqual(decision.move, (0, 2))

    def test_blocks_opponent_instead_of_cooperating(self):
        game = ConnectN()
        for player in (1, -1):
            state = State((-player, -player, 0, 0, player, 0, 0, 0, 0), player, (0, 1))
            decision = MCTSAgent(game).select_move(state, game.legal_moves(state),
                                                   {"iterations": 1000}, random.Random(42))
            self.assertEqual(decision.move, (0, 2))

    def test_draw_rollout_and_terminal_rejection(self):
        game = ConnectN()
        bot = MCTSAgent(game)
        state = State((1, -1, 1, 1, -1, -1, -1, 1, 0), 1, (2, 1))
        decision = bot.select_move(state, game.legal_moves(state), {"iterations": 10}, random.Random(1))
        self.assertEqual(decision.move, (2, 2))
        self.assertEqual(decision.metrics["candidates"][0]["wins"], 5)
        terminal = game.apply_move(state, decision.move)
        self.assertEqual(bot._rollout(terminal, random.Random(1)), 0)
        with self.assertRaises(ValueError):
            bot.select_move(terminal, [], {}, random.Random(1))

    def test_gomoku_rollouts_return_legal_seeded_decisions(self):
        game = ConnectN("gomoku", 15, 5)
        state = game.initial_state()
        bot = MCTSAgent(game)
        first = bot.select_move(state, game.legal_moves(state), {"iterations": 10}, random.Random(3))
        self.assertEqual(first, bot.select_move(state, game.legal_moves(state),
                                               {"iterations": 10}, random.Random(3)))
        self.assertEqual(len(first.metrics["candidates"]), 10)
        self.assertIn(first.move, game.legal_moves(state))

    def test_invalid_parameters_rejected(self):
        game = ConnectN()
        for c in (-1, True, "1.4", math.nan, math.inf):
            with self.subTest(c=c), self.assertRaises(ValueError):
                MCTSAgent(game, c=c)
        for iterations in (0, -1, True, 1.5, 1_000_001):
            with self.subTest(iterations=iterations), self.assertRaises(ValueError):
                MCTSAgent(game).select_move(game.initial_state(), game.legal_moves(game.initial_state()),
                                             {"iterations": iterations}, random.Random(1))

    def test_all_uct_variants_and_heuristic_rollout_deterministic_and_conserve_visits(self):
        for game_cfg in (ConnectN(), ConnectN("gomoku", 15, 5)):
            state = game_cfg.initial_state()
            if game_cfg.name == "gomoku":
                state = game_cfg.apply_move(state, (7, 7))
                state = game_cfg.apply_move(state, (7, 8))
            legal = game_cfg.legal_moves(state)
            for variant in ("standard", "no_sqrt", "no_log"):
                for policy in ("random", "heuristic"):
                    with self.subTest(game=game_cfg.name, variant=variant, policy=policy):
                        bot = MCTSAgent(game_cfg, c=1.4, rollout_policy=policy, uct_variant=variant)
                        d1 = bot.select_move(state, legal, {"iterations": 30}, random.Random(99))
                        d2 = bot.select_move(state, legal, {"iterations": 30}, random.Random(99))
                        self.assertEqual(d1, d2)
                        self.assertIn(d1.move, legal)
                        self.assertEqual(d1.metrics["uct_variant"], variant)
                        self.assertEqual(d1.metrics["rollout"], policy)
                        self.assertEqual(sum(c["visits"] for c in d1.metrics["candidates"]), 30)
