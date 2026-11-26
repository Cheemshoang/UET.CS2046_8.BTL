import random

from src.contracts import Move, State

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _build_masks_and_zobrist(size: int, connect: int):
    horiz_start_mask = 0
    anti_start_mask = 0
    for r in range(size):
        for c in range(size):
            idx = r * size + c
            if c <= size - connect:
                horiz_start_mask |= 1 << idx
            if r <= size - connect and c >= connect - 1:
                anti_start_mask |= 1 << idx
    rng = random.Random(0xC044EC70 + size * 100 + connect)
    zobrist_pieces = {
        1: tuple(rng.getrandbits(64) for _ in range(size * size)),
        -1: tuple(rng.getrandbits(64) for _ in range(size * size)),
    }
    zobrist_turn = rng.getrandbits(64)
    return horiz_start_mask, anti_start_mask, zobrist_pieces, zobrist_turn


_CACHE = {
    (3, 3): _build_masks_and_zobrist(3, 3),
    (15, 5): _build_masks_and_zobrist(15, 5),
}


class ConnectN:
    def __init__(self, name="tic_tac_toe", size=3, connect=3):
        if (name, size, connect) not in (
            ("tic_tac_toe", 3, 3), ("gomoku", 15, 5)
        ):
            raise ValueError("Supported games: tic_tac_toe (3/3), gomoku (15/5)")
        self.name, self.size, self.connect = name, size, connect
        (
            self._horiz_mask,
            self._anti_mask,
            self._zobrist_pieces,
            self._zobrist_turn,
        ) = _CACHE[(size, connect)]

    def initial_state(self):
        return State((0,) * (self.size * self.size))

    def compute_zobrist(self, board, to_move=1) -> int:
        h = 0 if to_move == 1 else self._zobrist_turn
        zp1 = self._zobrist_pieces[1]
        zp2 = self._zobrist_pieces[-1]
        for idx, stone in enumerate(board):
            if stone == 1:
                h ^= zp1[idx]
            elif stone == -1:
                h ^= zp2[idx]
        return h

    def to_bitboards(self, board) -> tuple[int, int]:
        bb1 = 0
        bb2 = 0
        for idx, stone in enumerate(board):
            if stone == 1:
                bb1 |= 1 << idx
            elif stone == -1:
                bb2 |= 1 << idx
        return bb1, bb2

    def bitboard_has_won(self, bb: int) -> bool:
        if not bb:
            return False
        s = self.size
        if self.connect == 3:
            # Horizontal (step 1)
            if (bb & (bb >> 1) & (bb >> 2) & self._horiz_mask) != 0:
                return True
            # Vertical (step s)
            if (bb & (bb >> s) & (bb >> (2 * s))) != 0:
                return True
            # Main diagonal (step s + 1)
            if (bb & (bb >> (s + 1)) & (bb >> (2 * (s + 1))) & self._horiz_mask) != 0:
                return True
            # Anti-diagonal (step s - 1)
            if (bb & (bb >> (s - 1)) & (bb >> (2 * (s - 1))) & self._anti_mask) != 0:
                return True
            return False
        else:
            # connect == 5
            # Horizontal (step 1)
            m = bb & (bb >> 1)
            m &= m >> 2
            if (m & (bb >> 4) & self._horiz_mask) != 0:
                return True
            # Vertical (step s)
            m = bb & (bb >> s)
            m &= m >> (2 * s)
            if (m & (bb >> (4 * s))) != 0:
                return True
            # Main diagonal (step s + 1)
            d1 = s + 1
            m = bb & (bb >> d1)
            m &= m >> (2 * d1)
            if (m & (bb >> (4 * d1)) & self._horiz_mask) != 0:
                return True
            # Anti-diagonal (step s - 1)
            d2 = s - 1
            m = bb & (bb >> d2)
            m &= m >> (2 * d2)
            if (m & (bb >> (4 * d2)) & self._anti_mask) != 0:
                return True
            return False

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
        base_zobrist = state.zobrist
        if base_zobrist == 0 and any(state.board):
            base_zobrist = self.compute_zobrist(state.board, state.to_move)
        next_zobrist = base_zobrist ^ self._zobrist_pieces[state.to_move][index] ^ self._zobrist_turn
        return State(tuple(board), -state.to_move, (row, col), zobrist=next_zobrist)
