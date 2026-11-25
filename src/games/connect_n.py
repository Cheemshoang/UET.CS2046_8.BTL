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
        return self._winning_line(state.board, state.last_move)

    def _winning_line(self, board, last_move):
        if last_move is None:
            return []
        row, col = last_move
        stone = board[row * self.size + col]
        if not stone:
            return []
        for dr, dc in DIRECTIONS:
            line = [(row, col)]
            for sign in (-1, 1):
                r, c = row + dr * sign, col + dc * sign
                while 0 <= r < self.size and 0 <= c < self.size:
                    if board[r * self.size + c] != stone:
                        break
                    line.append((r, c))
                    r, c = r + dr * sign, c + dc * sign
            if len(line) >= self.connect:
                return line
        return []

    def random_rollout(self, state, rng):
        """Private-board fast path; all moves originate from legal empty cells."""
        result = self.outcome(state)
        if result is not None:
            return result
        moves = [divmod(i, self.size) for i, stone in enumerate(state.board) if not stone]
        rng.shuffle(moves)
        board, player = list(state.board), state.to_move
        for move in moves:
            row, col = move
            board[row * self.size + col] = player
            if self._winning_line(board, move):
                return player
            player = -player
        return 0

    def heuristic_rollout(self, state, rng):
        from src.games.evaluation import heuristic_move

        result = self.outcome(state)
        if result is not None:
            return result
        board, player = list(state.board), state.to_move
        for _ in range(board.count(0)):
            move = heuristic_move(self, board, player, rng)
            row, col = move
            board[row * self.size + col] = player
            if self._winning_line(board, move):
                return player
            player = -player
        return 0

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
