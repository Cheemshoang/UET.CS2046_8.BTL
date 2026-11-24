import unittest

from src.contracts import State
from src.games.connect_n import ConnectN


class GameTests(unittest.TestCase):
    def test_wins_four_directions_and_overline(self):
        game = ConnectN("gomoku", 15, 5)
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for player in (1, -1):
                for length in (5, 6):
                    board = [0] * 225
                    line = [(3 + i * dr, 8 + i * dc) for i in range(length)]
                    for r, c in line:
                        board[r * 15 + c] = player
                    state = State(tuple(board), -player, line[length // 2])
                    self.assertEqual(game.outcome(state), player)
                    self.assertEqual(set(game.winning_line(state)), set(line))

    def test_draw_and_terminal_rejection(self):
        game = ConnectN()
        state = game.initial_state()
        for move in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 0), (1, 2), (2, 1), (2, 0), (2, 2)):
            state = game.apply_move(state, move)
        self.assertEqual(game.outcome(state), 0)
        self.assertEqual(game.legal_moves(state), [])
        with self.assertRaises(ValueError):
            game.apply_move(state, (0, 0))

    def test_boundary_validation_and_immutable_state(self):
        game = ConnectN()
        state = game.initial_state()
        moved = game.apply_move(state, (0, 0))
        self.assertEqual(state.board, (0,) * 9)
        self.assertEqual(moved.to_move, -1)
        for move in ((-1, 0), (3, 0), (0, 0), (True, 1), (1.5, 1), "00", (0,)):
            with self.subTest(move=move), self.assertRaises(ValueError):
                game.apply_move(moved, move)

    def test_win_at_border_without_row_wrap(self):
        game = ConnectN("gomoku", 15, 5)
        board = [0] * 225
        for i in (13, 14, 15, 16, 17):
            board[i] = 1
        self.assertIsNone(game.outcome(State(tuple(board), -1, (1, 2))))
        for c in range(5):
            board[c] = -1
        self.assertEqual(game.outcome(State(tuple(board), 1, (0, 4))), -1)
