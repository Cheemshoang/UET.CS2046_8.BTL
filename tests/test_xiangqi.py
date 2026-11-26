import random
import unittest

from src.contracts import State
from src.games.xiangqi import (
    ADVISOR,
    CANNON,
    ELEPHANT,
    GENERAL,
    HORSE,
    ROOK,
    SOLDIER,
    Xiangqi,
)
from src.games.xiangqi_eval import candidates, evaluate, move_priority
from src.strategies.mcts import MCTSAgent
from src.strategies.minimax import MinimaxAgent


def _empty_board_with_generals(red_gen=(9, 4), black_gen=(0, 3)):
    board = [0] * 90
    if red_gen is not None:
        board[red_gen[0] * 9 + red_gen[1]] = GENERAL
    if black_gen is not None:
        board[black_gen[0] * 9 + black_gen[1]] = -GENERAL
    return board


class XiangqiTests(unittest.TestCase):
    def test_initial_state_has_32_pieces_and_44_opening_moves(self):
        game = Xiangqi()
        state = game.initial_state()
        self.assertEqual(len(state.board), 90)
        self.assertEqual(sum(1 for p in state.board if p > 0), 16)
        self.assertEqual(sum(1 for p in state.board if p < 0), 16)
        legal = game.legal_moves(state)
        self.assertEqual(len(legal), 44)
        self.assertIsNone(game.outcome(state))

    def test_horse_leg_blocking_and_elephant_eye_blocking(self):
        game = Xiangqi()
        # Horse at (5, 4), blocked upwards at (4, 4)
        board = _empty_board_with_generals(red_gen=(9, 4), black_gen=(0, 3))
        board[5 * 9 + 4] = HORSE
        board[4 * 9 + 4] = SOLDIER  # Blocks (-2, -1) and (-2, +1)
        # Elephant at (9, 2), eye blocked at (8, 3)
        board[9 * 9 + 2] = ELEPHANT
        board[8 * 9 + 3] = SOLDIER  # Blocks (7, 4)

        state = State(tuple(board), to_move=1)
        legal = set(game.legal_moves(state))

        # Blocked horse moves
        self.assertNotIn((5, 4, 3, 3), legal)
        self.assertNotIn((5, 4, 3, 5), legal)
        # Unblocked horse moves
        self.assertIn((5, 4, 7, 3), legal)
        self.assertIn((5, 4, 7, 5), legal)

        # Blocked elephant move to (7, 4), unblocked to (7, 0)
        self.assertNotIn((9, 2, 7, 4), legal)
        self.assertIn((9, 2, 7, 0), legal)

        # Elephant cannot cross river from (5, 2) to (3, 0)
        board2 = _empty_board_with_generals()
        board2[5 * 9 + 2] = ELEPHANT
        legal2 = set(game.legal_moves(State(tuple(board2), to_move=1)))
        self.assertNotIn((5, 2, 3, 0), legal2)
        self.assertIn((5, 2, 7, 0), legal2)

    def test_cannon_screen_capture_and_non_capture_movement(self):
        game = Xiangqi()
        board = _empty_board_with_generals(red_gen=(9, 4), black_gen=(0, 3))
        board[7 * 9 + 1] = CANNON
        board[5 * 9 + 1] = SOLDIER      # Screen (ngoi)
        board[2 * 9 + 1] = -ROOK        # Target enemy behind 1 screen
        board[1 * 9 + 1] = -HORSE       # Behind 2 pieces (cannot capture)

        state = State(tuple(board), to_move=1)
        legal = set(game.legal_moves(state))

        # Can slide before screen
        self.assertIn((7, 1, 6, 1), legal)
        # Cannot capture screen or empty square behind screen
        self.assertNotIn((7, 1, 5, 1), legal)
        self.assertNotIn((7, 1, 4, 1), legal)
        # Can capture enemy Rook over exactly 1 screen
        self.assertIn((7, 1, 2, 1), legal)
        # Cannot jump over 2 pieces to capture Horse
        self.assertNotIn((7, 1, 1, 1), legal)

    def test_palace_bounds_and_soldier_river_crossing(self):
        game = Xiangqi()
        board = _empty_board_with_generals(red_gen=(7, 4), black_gen=(0, 3))
        board[8 * 9 + 4] = ADVISOR
        board[6 * 9 + 0] = SOLDIER  # Not crossed river yet
        board[4 * 9 + 2] = SOLDIER  # Crossed river

        state = State(tuple(board), to_move=1)
        legal = set(game.legal_moves(state))

        # General at (7, 4) cannot leave palace to row 6
        self.assertNotIn((7, 4, 6, 4), legal)
        # Advisor at (8, 4) can move diagonally inside palace
        self.assertIn((8, 4, 7, 3), legal)
        self.assertIn((8, 4, 9, 5), legal)
        # Soldier at (6, 0) only moves forward to (5, 0), not sideways
        self.assertIn((6, 0, 5, 0), legal)
        self.assertNotIn((6, 0, 6, 1), legal)
        # Soldier at (4, 2) can move forward and sideways, never backward
        self.assertIn((4, 2, 3, 2), legal)
        self.assertIn((4, 2, 4, 1), legal)
        self.assertIn((4, 2, 4, 3), legal)
        self.assertNotIn((4, 2, 5, 2), legal)

    def test_flying_general_prohibition_and_mandatory_check_evasion(self):
        game = Xiangqi()
        # Both generals on col 4, separated only by Red Rook at (5, 4)
        board = _empty_board_with_generals(red_gen=(9, 4), black_gen=(0, 4))
        board[5 * 9 + 4] = ROOK
        state = State(tuple(board), to_move=1)
        legal = set(game.legal_moves(state))

        # Rook at (5, 4) cannot move horizontally off col 4 because it would expose Flying Generals
        self.assertNotIn((5, 4, 5, 3), legal)
        self.assertIn((5, 4, 4, 4), legal)

        # When Red General is in check by Black Rook at (9, 0), Red must evade/block/capture
        board_check = _empty_board_with_generals(red_gen=(9, 4), black_gen=(0, 3))
        board_check[9 * 9 + 0] = -ROOK
        board_check[6 * 9 + 8] = SOLDIER
        state_check = State(tuple(board_check), to_move=1)
        legal_check = set(game.legal_moves(state_check))
        # Unrelated soldier move is illegal while in check
        self.assertNotIn((6, 8, 5, 8), legal_check)
        # General stepping to (8, 4) is legal
        self.assertIn((9, 4, 8, 4), legal_check)

    def test_checkmate_stalemate_loss_and_threefold_repetition_draw(self):
        game = Xiangqi()
        # Red General at (9, 4) trapped by Black Rooks at (8, 0) and (9, 0)
        board = _empty_board_with_generals(red_gen=(9, 4), black_gen=(0, 3))
        board[8 * 9 + 0] = -ROOK
        board[9 * 9 + 0] = -ROOK
        state = State(tuple(board), to_move=1)
        self.assertEqual(game.legal_moves(state), [])
        self.assertEqual(game.outcome(state), -1)

        # Threefold repetition produces draw (outcome == 0)
        rep_state = game.initial_state()
        cycle = [
            (9, 0, 8, 0),  # Red Rook up
            (0, 0, 1, 0),  # Black Rook down
            (8, 0, 9, 0),  # Red Rook back
            (1, 0, 0, 0),  # Black Rook back -> 2nd time at initial position
            (9, 0, 8, 0),
            (0, 0, 1, 0),
            (8, 0, 9, 0),
            (1, 0, 0, 0),  # 3rd time at initial position -> Draw!
        ]
        for mv in cycle:
            rep_state = game.apply_move(rep_state, mv)
        self.assertEqual(game.outcome(rep_state), 0)
        self.assertEqual(game.legal_moves(rep_state), [])

    def test_mvv_lva_and_ai_agents_on_xiangqi(self):
        game = Xiangqi()
        board = _empty_board_with_generals(red_gen=(9, 4), black_gen=(0, 3))
        board[5 * 9 + 4] = SOLDIER
        board[4 * 9 + 4] = -ROOK
        board[5 * 9 + 0] = ROOK
        state = State(tuple(board), to_move=1)

        # Soldier capturing Rook has higher MVV-LVA priority than non-capture
        p_cap = move_priority(game, state, (5, 4, 4, 4))
        p_quiet = move_priority(game, state, (5, 0, 4, 0))
        self.assertGreater(p_cap, p_quiet)
        cands = candidates(game, state, limit=5)
        self.assertEqual(cands[0], (5, 4, 4, 4))

        mm_bot = MinimaxAgent(game, max_candidates=6, alpha_beta=True, use_tt=True)
        mm_dec = mm_bot.select_move(state, game.legal_moves(state), {"depth": 2}, random.Random(42))
        self.assertEqual(mm_dec.move, (5, 4, 4, 4))

        mcts_bot = MCTSAgent(game, c=1.4, rollout_policy="heuristic", max_rollout_steps=12)
        mcts_dec = mcts_bot.select_move(state, game.legal_moves(state), {"iterations": 25}, random.Random(42))
        self.assertIn(mcts_dec.move, game.legal_moves(state))
        self.assertGreater(evaluate(game, game.apply_move(state, (5, 4, 4, 4))) * -1, evaluate(game, state))
