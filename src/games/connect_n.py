from src.contracts import Move, State

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


class ConnectN:
    def __init__(self, name="tic_tac_toe", size=3, connect=3):
        if (name, size, connect) not in (
            ("tic_tac_toe", 3, 3), ("gomoku", 15, 5)
        ):
            raise ValueError("Supported games: tic_tac_toe (3/3), gomoku (15/5)")
        self.name, self.size, self.connect = name, size, connect

    def initial_state(self):
        return State((0,) * (self.size * self.size))

    def legal_moves(self, state):
        if self.outcome(state) is not None:
            return []
        return [divmod(i, self.size) for i, stone in enumerate(state.board) if not stone]

    def winning_line(self, state):
        if state.last_move is None:
            return []
        row, col = state.last_move
        stone = state.board[row * self.size + col]
        if not stone:
            return []
        for dr, dc in DIRECTIONS:
            line = [(row, col)]
            for sign in (-1, 1):
                r, c = row + dr * sign, col + dc * sign
                while 0 <= r < self.size and 0 <= c < self.size:
                    if state.board[r * self.size + c] != stone:
                        break
                    line.append((r, c))
                    r, c = r + dr * sign, c + dc * sign
            if len(line) >= self.connect:
                return line
        return []

    def outcome(self, state):
        if self.winning_line(state):
            row, col = state.last_move
            return state.board[row * self.size + col]
        return None if 0 in state.board else 0

    def apply_move(self, state, move):
        if (not isinstance(move, (tuple, list)) or len(move) != 2
                or any(type(v) is not int for v in move)):
            raise ValueError("Move must contain two integer coordinates")
        row, col = move
        if not (0 <= row < self.size and 0 <= col < self.size):
            raise ValueError("Move is outside the board")
        if self.outcome(state) is not None:
            raise ValueError("Game has already ended")
        index = row * self.size + col
        if state.board[index]:
            raise ValueError("Cell is occupied")
        board = list(state.board)
        board[index] = state.to_move
        return State(tuple(board), -state.to_move, (row, col))
