import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.contracts import State
from src.games.connect_n import ConnectN
from src.games.xiangqi import GENERAL, ROOK, Xiangqi
from src.simulation.config import load_configs
from src.simulation.match import play_match
from src.strategies.connect_n_rollout import tic_choices
from src.strategies.mcts import MCTSAgent, UCT_VARIANTS


class TreePolicyTests(unittest.TestCase):
    def test_default_and_explicit_all_preserve_decisions(self):
        for game in (ConnectN(), ConnectN("gomoku", 15, 5), Xiangqi()):
            state = game.initial_state()
            legal = game.legal_moves(state)
            params = {"max_rollout_steps": 1}
            implicit = MCTSAgent(game, **params).select_move(
                state, legal, {"iterations": 5}, random.Random(42))
            explicit = MCTSAgent(game, tree_policy="all", **params).select_move(
                state, legal, {"iterations": 5}, random.Random(42))
            self.assertEqual(implicit, explicit)
            self.assertEqual(implicit.metrics["root_legal_count"], len(legal))
            self.assertEqual(implicit.metrics["root_candidate_count"], len(legal))

    def test_connect_n_wins_and_blocks_with_one_iteration_for_either_side(self):
        for game in (ConnectN(), ConnectN("gomoku", 15, 5)):
            for player in (1, -1):
                for winning in (False, True):
                    if game.size == 3:
                        threat = player if winning else -player
                        board = (threat, threat, 0, -threat, 0, 0, 0, -threat, 0)
                        expected = (0, 2)
                    else:
                        board = [0] * 225
                        threat = player if winning else -player
                        board[7 * 15 + 4] = -threat
                        for col in range(5, 9):
                            board[7 * 15 + col] = threat
                        expected = (7, 9)
                    state = State(tuple(board), player)
                    for rollout in ("random", "heuristic"):
                        bot = MCTSAgent(game, tree_policy="heuristic",
                                        rollout_policy=rollout, max_rollout_steps=1)
                        decision = bot.select_move(state, game.legal_moves(state),
                                                   {"iterations": 1}, random.Random(42))
                        self.assertEqual(decision.move, expected)
                        self.assertEqual(decision.metrics["root_candidate_count"], 1)

    def test_tic_fork_defense_and_gomoku_fork_defenses_survive_filtering(self):
        game = ConnectN()
        state = State((1, 0, 0, 0, -1, 0, 0, 0, 1), -1, (2, 2))
        bot = MCTSAgent(game, tree_policy="heuristic")
        self.assertEqual(set(bot._tree_moves(state, game.legal_moves(state))),
                         {(0, 1), (1, 0), (1, 2), (2, 1)})
        game = ConnectN("gomoku", 15, 5)
        for player in (1, -1):
            board = [0] * 225
            for col in (5, 6, 7):
                board[7 * 15 + col] = -player
            board[8 * 15 + 6] = player
            state = State(tuple(board), player, (7, 7))
            filtered = MCTSAgent(game, tree_policy="heuristic")._tree_moves(
                state, game.legal_moves(state))
            self.assertTrue({(7, 4), (7, 8)}.issubset(filtered))

    def test_filter_applies_to_root_and_children_without_mutating_inputs(self):
        game = ConnectN("gomoku", 15, 5)
        state = game.initial_state()
        legal = game.legal_moves(state)
        original_legal = list(legal)
        bot = MCTSAgent(game, tree_policy="heuristic", max_rollout_steps=1)
        with patch.object(bot, "_tree_moves", wraps=bot._tree_moves) as select:
            decision = bot.select_move(state, legal, {"iterations": 2}, random.Random(42))
        self.assertEqual(select.call_count, 3)
        self.assertEqual(decision.move, (7, 7))
        self.assertEqual(decision.metrics["root_candidate_count"], 1)
        for call in select.call_args_list[1:]:
            position, moves = call.args
            self.assertLess(len(bot._tree_moves(position, moves)), len(moves))
        self.assertEqual(state, game.initial_state())
        self.assertEqual(legal, original_legal)

    def test_terminal_children_are_not_filtered_or_expanded_again(self):
        game = ConnectN()
        state = State((1, 1, 0, -1, -1, 0, 0, 0, 0), 1)
        bot = MCTSAgent(game, tree_policy="heuristic")
        with patch("src.strategies.mcts.tic_choices", wraps=tic_choices) as choices:
            decision = bot.select_move(state, game.legal_moves(state),
                                       {"iterations": 5}, random.Random(42))
        self.assertEqual(choices.call_count, 1)
        self.assertEqual(decision.metrics["nodes"], 2)
        self.assertEqual(decision.metrics["candidates"][0]["wins"], 5)

    def test_xiangqi_keeps_check_evasions_and_finds_quiet_mate(self):
        game = Xiangqi()
        board = [0] * 90
        board[9 * 9 + 4] = GENERAL
        board[3] = -GENERAL
        board[5 * 9 + 4] = -ROOK
        board[8 * 9] = ROOK
        state = State(tuple(board), 1)
        legal = game.legal_moves(state)
        self.assertTrue(game.is_in_check(state.board, 1))
        self.assertGreater(len(legal), 1)
        bot = MCTSAgent(game, tree_policy="heuristic", max_rollout_steps=1)
        self.assertEqual(set(bot._tree_moves(state, legal)), set(legal))
        board[5 * 9 + 4] = 0
        board[8 * 9] = 0
        board[9] = ROOK
        board[2 * 9 + 4] = ROOK
        for player in (1, -1):
            position = tuple(board) if player == 1 else tuple(-p for p in reversed(board))
            state = State(position, player)
            legal = game.legal_moves(state)
            wins = {move for move in legal if game.outcome(game.apply_move(state, move)) == player}
            self.assertTrue(wins)
            self.assertTrue(any(not state.board[m[2] * 9 + m[3]] for m in wins))
            decision = bot.select_move(state, legal, {"iterations": 1}, random.Random(42))
            self.assertIn(decision.move, wins)
            self.assertEqual(state.board, position)

    def test_policies_combine_with_rollouts_and_uct_variants(self):
        for game in (ConnectN(), ConnectN("gomoku", 15, 5), Xiangqi()):
            state = game.initial_state()
            legal = game.legal_moves(state)
            for tree in ("all", "heuristic"):
                for rollout in ("random", "heuristic"):
                    for variant in UCT_VARIANTS:
                        with self.subTest(game=game.name, tree=tree, rollout=rollout, variant=variant):
                            bot = MCTSAgent(game, tree_policy=tree, rollout_policy=rollout,
                                            uct_variant=variant, max_rollout_steps=1)
                            # Enough visits to exercise UCT after the filtered opening move.
                            iterations = 3 if game.name != "xiangqi" else 1
                            first = bot.select_move(state, legal, {"iterations": iterations}, random.Random(42))
                            second = bot.select_move(state, legal, {"iterations": iterations}, random.Random(42))
                            self.assertEqual(first, second)
                            self.assertIn(first.move, legal)
                            self.assertEqual(first.metrics["tree_policy"], tree)
                            self.assertEqual(sum(c["visits"] for c in first.metrics["candidates"]), iterations)
                            self.assertLessEqual(first.metrics["nodes"], iterations + 1)

    def test_fallbacks_and_caller_move_restrictions(self):
        game = ConnectN()
        state = game.initial_state()
        bot = MCTSAgent(game, tree_policy="heuristic")
        self.assertEqual(bot._tree_moves(state, []), [])
        self.assertEqual(bot._tree_moves(state, [(0, 0)]), [(0, 0)])
        with patch("src.strategies.mcts.tic_choices", return_value=[0, 4]):
            self.assertEqual(bot._tree_moves(state, [(0, 0)]), [(0, 0)])
        unknown = MCTSAgent(SimpleNamespace(name="other"), tree_policy="heuristic")
        self.assertEqual(unknown._tree_moves(state, [(0, 0), (1, 1)]), [(0, 0), (1, 1)])

    def test_puct_and_gumbel_apply_heuristic_root_filter(self):
        game = ConnectN()
        state = game.initial_state()
        for variant in ("puct", "gumbel"):
            with self.subTest(variant=variant):
                bot = MCTSAgent(game, tree_policy="heuristic", uct_variant=variant,
                                rollout_policy="heuristic")
                decision = bot.select_move(state, game.legal_moves(state),
                                           {"iterations": 4}, random.Random(42))
                self.assertEqual(decision.move, (1, 1))
                self.assertEqual(decision.metrics["root_legal_count"], 9)
                self.assertEqual(decision.metrics["root_candidate_count"], 1)
                self.assertEqual([tuple(c["move"]) for c in decision.metrics["candidates"]], [(1, 1)])

    def test_invalid_tree_policy_is_rejected(self):
        for policy in (None, "", "random", True, [], {}):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                MCTSAgent(ConnectN(), tree_policy=policy)

    def test_pilot_changes_only_tree_policy_and_worker_logs_metrics(self):
        configs = load_configs("configs/mcts-tree-policy-pilot.json")
        self.assertEqual(len(configs), 6)
        self.assertEqual(sum(cfg["games"] for cfg in configs), 12)
        for old, new in zip(configs[::2], configs[1::2]):
            self.assertEqual(old["seed"], 80042)
            self.assertTrue(old["swap_sides"])
            self.assertEqual(old["players"][0], new["players"][0])
            old_mcts, new_mcts = old["players"][1], new["players"][1]
            self.assertEqual(old_mcts["budget"], new_mcts["budget"])
            self.assertEqual(old_mcts["params"]["tree_policy"], "all")
            self.assertEqual(new_mcts["params"]["tree_policy"], "heuristic")
            self.assertEqual({k: v for k, v in old_mcts["params"].items() if k != "tree_policy"},
                             {k: v for k, v in new_mcts["params"].items() if k != "tree_policy"})
        config = configs[1]
        config["players"][1]["budget"]["iterations"] = 10
        for index in (0, 1):
            match = play_match(config, index)
            self.assertEqual(match["reason"], "normal")
            game = ConnectN()
            state = game.initial_state()
            for turn in match["moves"]:
                if "iterations" in turn["metrics"]:
                    self.assertEqual(turn["metrics"]["tree_policy"], "heuristic")
                    self.assertEqual(turn["metrics"]["root_legal_count"], len(game.legal_moves(state)))
                state = game.apply_move(state, turn["move"])
            self.assertEqual(game.outcome(state), match["result"])
