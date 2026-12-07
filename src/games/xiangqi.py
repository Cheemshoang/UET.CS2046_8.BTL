import random

from src.contracts import State, StepMove

ROWS = 10
COLS = 9

GENERAL = 1
ADVISOR = 2
ELEPHANT = 3
HORSE = 4
ROOK = 5
CANNON = 6
SOLDIER = 7

INITIAL_BOARD = (
    -5, -4, -3, -2, -1, -2, -3, -4, -5,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     0, -6,  0,  0,  0,  0,  0, -6,  0,
    -7,  0, -7,  0, -7,  0, -7,  0, -7,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     7,  0,  7,  0,  7,  0,  7,  0,  7,
     0,  6,  0,  0,  0,  0,  0,  6,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     5,  4,  3,  2,  1,  2,  3,  4,  5,
)

ORTHOGONAL = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIAGONAL = ((-1, -1), (-1, 1), (1, -1), (1, 1))
HORSE_DELTAS = (
    (-2, -1, -1, 0),
    (-2,  1, -1, 0),
    ( 2, -1,  1, 0),
    ( 2,  1,  1, 0),
    (-1, -2,  0, -1),
    ( 1, -2,  0, -1),
    (-1,  2,  0,  1),
    ( 1,  2,  0,  1),
)


def _init_zobrist():
    mask = 0xFFFFFFFFFFFFFFFF
    s = 0xC0FFEE123456789

    def next_u64() -> int:
        nonlocal s
        s = (s + 0x9E3779B97F4A7C15) & mask
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return (z ^ (z >> 31)) & mask

    # Advance past cn_piece[2][225] and cn_turn (451 values) to match cpp/engine.cpp ZobristTables bit-for-bit
    for _ in range(2 * 225 + 1):
        next_u64()

    table = {}
    for p in range(15):
        piece = p - 7
        row = tuple(next_u64() for _ in range(ROWS * COLS))
        if piece != 0:
            table[piece] = row
    turn_hash = next_u64()
    return table, turn_hash


_ZOBRIST_TABLE, _ZOBRIST_TURN = _init_zobrist()


def _in_palace(row: int, col: int, player: int) -> bool:
    if not (3 <= col <= 5):
        return False
    return (7 <= row <= 9) if player == 1 else (0 <= row <= 2)


def _in_own_half(row: int, player: int) -> bool:
    return (5 <= row <= 9) if player == 1 else (0 <= row <= 4)


class Xiangqi:
    def __init__(self, name="xiangqi", max_halfmoves=120):
        if name != "xiangqi":
            raise ValueError("Xiangqi game name must be 'xiangqi'")
        if type(max_halfmoves) is not int or max_halfmoves < 1:
            raise ValueError("max_halfmoves must be a positive integer")
        self.name = name
        self.rows = ROWS
        self.cols = COLS
        self.max_halfmoves = max_halfmoves

    def compute_zobrist(self, board, to_move=1) -> int:
        h = 0 if to_move == 1 else _ZOBRIST_TURN
        for idx, piece in enumerate(board):
            if piece:
                h ^= _ZOBRIST_TABLE[piece][idx]
        return h

    def initial_state(self) -> State:
        z = self.compute_zobrist(INITIAL_BOARD, 1)
        return State(
            board=INITIAL_BOARD,
            to_move=1,
            last_move=None,
            halfmove_clock=0,
            zobrist=z,
            history=(z,),
        )

    def _find_general(self, board, player: int):
        target = GENERAL * player
        if player == 1:
            for r in (9, 8, 7):
                base = r * 9
                for c in (4, 3, 5):
                    if board[base + c] == target:
                        return r, c
        else:
            for r in (0, 1, 2):
                base = r * 9
                for c in (4, 3, 5):
                    if board[base + c] == target:
                        return r, c
        for idx, piece in enumerate(board):
            if piece == target:
                return divmod(idx, 9)
        return None

    def is_in_check(self, board, player: int, gen_pos=None) -> bool:
        if gen_pos is None:
            gen_pos = self._find_general(board, player)
            if gen_pos is None:
                return True
        gr, gc = gen_pos
        enemy = -player
        enemy_rook = enemy * ROOK
        enemy_gen = enemy * GENERAL
        enemy_cannon = enemy * CANNON

        # 1. Orthogonal rays from General: enemy Rook, enemy General (flying general), or enemy Cannon (with 1 screen)
        for dr, dc in ORTHOGONAL:
            screens = 0
            r, c = gr + dr, gc + dc
            while 0 <= r < 10 and 0 <= c < 9:
                piece = board[r * 9 + c]
                if piece != 0:
                    if screens == 0:
                        if piece == enemy_rook or piece == enemy_gen:
                            return True
                    elif screens == 1:
                        if piece == enemy_cannon:
                            return True
                        break
                    screens += 1
                    if screens > 1:
                        break
                r += dr
                c += dc

        # 2. Enemy Horse attacks (the horse leg is adjacent to the enemy horse)
        enemy_horse = enemy * HORSE
        for dr, dc, leg_dr, leg_dc in HORSE_DELTAS:
            hr, hc = gr - dr, gc - dc
            if 0 <= hr < 10 and 0 <= hc < 9 and board[hr * 9 + hc] == enemy_horse:
                if board[(hr + leg_dr) * 9 + (hc + leg_dc)] == 0:
                    return True

        # 3. Enemy Soldier attacks
        enemy_soldier = enemy * SOLDIER
        enemy_forward = -1 if enemy == 1 else 1
        sr = gr - enemy_forward
        if 0 <= sr < 10 and board[sr * 9 + gc] == enemy_soldier:
            return True
        if gc > 0 and board[gr * 9 + gc - 1] == enemy_soldier:
            return True
        if gc < 8 and board[gr * 9 + gc + 1] == enemy_soldier:
            return True

        return False

    def _pseudo_moves_for_piece(self, board, r: int, c: int, piece: int):
        player = 1 if piece > 0 else -1
        kind = abs(piece)

        if kind == GENERAL:
            for dr, dc in ORTHOGONAL:
                nr, nc = r + dr, c + dc
                if _in_palace(nr, nc, player) and board[nr * 9 + nc] * player <= 0:
                    yield (r, c, nr, nc)

        elif kind == ADVISOR:
            for dr, dc in DIAGONAL:
                nr, nc = r + dr, c + dc
                if _in_palace(nr, nc, player) and board[nr * 9 + nc] * player <= 0:
                    yield (r, c, nr, nc)

        elif kind == ELEPHANT:
            for dr, dc in DIAGONAL:
                nr, nc = r + 2 * dr, c + 2 * dc
                if 0 <= nr < 10 and 0 <= nc < 9 and _in_own_half(nr, player):
                    if board[(r + dr) * 9 + (c + dc)] == 0 and board[nr * 9 + nc] * player <= 0:
                        yield (r, c, nr, nc)

        elif kind == HORSE:
            for dr, dc, leg_dr, leg_dc in HORSE_DELTAS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 10 and 0 <= nc < 9:
                    if board[(r + leg_dr) * 9 + (c + leg_dc)] == 0 and board[nr * 9 + nc] * player <= 0:
                        yield (r, c, nr, nc)

        elif kind == ROOK:
            for dr, dc in ORTHOGONAL:
                nr, nc = r + dr, c + dc
                while 0 <= nr < 10 and 0 <= nc < 9:
                    target = board[nr * 9 + nc]
                    if target == 0:
                        yield (r, c, nr, nc)
                    else:
                        if target * player < 0:
                            yield (r, c, nr, nc)
                        break
                    nr += dr
                    nc += dc

        elif kind == CANNON:
            for dr, dc in ORTHOGONAL:
                nr, nc = r + dr, c + dc
                jumped = False
                while 0 <= nr < 10 and 0 <= nc < 9:
                    target = board[nr * 9 + nc]
                    if not jumped:
                        if target == 0:
                            yield (r, c, nr, nc)
                        else:
                            jumped = True
                    else:
                        if target != 0:
                            if target * player < 0:
                                yield (r, c, nr, nc)
                            break
                    nr += dr
                    nc += dc

        elif kind == SOLDIER:
            forward = -1 if player == 1 else 1
            nr = r + forward
            if 0 <= nr < 10 and board[nr * 9 + c] * player <= 0:
                yield (r, c, nr, c)
            if not _in_own_half(r, player):
                for dc in (-1, 1):
                    nc = c + dc
                    if 0 <= nc < 9 and board[r * 9 + nc] * player <= 0:
                        yield (r, c, r, nc)

    def _is_legal_step(
        self,
        board_list: list,
        move: StepMove,
        player: int,
        gen_pos=None,
        currently_in_check: bool = True,
    ) -> bool:
        fr, fc, tr, tc = move
        from_idx = fr * 9 + fc
        moving_piece = board_list[from_idx]
        is_gen = abs(moving_piece) == GENERAL

        # Fast path: if general is not currently in check and a non-general piece moves
        # without touching the general's rank, file, or 2-square horse neighborhood, it cannot expose check.
        if not currently_in_check and not is_gen and gen_pos is not None:
            gr, gc = gen_pos
            if (
                fr != gr
                and fc != gc
                and tr != gr
                and tc != gc
                and (abs(fr - gr) > 2 or abs(fc - gc) > 2)
            ):
                return True

        to_idx = tr * 9 + tc
        captured_piece = board_list[to_idx]
        board_list[from_idx] = 0
        board_list[to_idx] = moving_piece
        new_gen_pos = (tr, tc) if is_gen else gen_pos
        in_check = self.is_in_check(board_list, player, gen_pos=new_gen_pos)
        board_list[from_idx] = moving_piece
        board_list[to_idx] = captured_piece
        return not in_check

    def _first_legal_move_on_list(self, board_list: list, player: int, gen_pos=None, currently_in_check=None):
        if gen_pos is None:
            gen_pos = self._find_general(board_list, player)
            if gen_pos is None:
                return None
        if currently_in_check is None:
            currently_in_check = self.is_in_check(board_list, player, gen_pos=gen_pos)
        indices = range(89, -1, -1) if player == 1 else range(90)
        for idx in indices:
            piece = board_list[idx]
            if piece * player > 0:
                r, c = divmod(idx, 9)
                for move in self._pseudo_moves_for_piece(board_list, r, c, piece):
                    if self._is_legal_step(board_list, move, player, gen_pos, currently_in_check):
                        return move
        return None

    def _has_legal_move_on_list(self, board_list: list, player: int, gen_pos=None, currently_in_check=None) -> bool:
        return self._first_legal_move_on_list(board_list, player, gen_pos, currently_in_check) is not None

    def _has_legal_move(self, board, player: int) -> bool:
        return self._has_legal_move_on_list(list(board), player)

    def _generate_legal_moves(self, board, player: int) -> list[StepMove]:
        gen_pos = self._find_general(board, player)
        if gen_pos is None:
            return []
        currently_in_check = self.is_in_check(board, player, gen_pos=gen_pos)
        board_list = list(board)
        moves = []
        for idx, piece in enumerate(board):
            if piece * player > 0:
                r, c = divmod(idx, 9)
                for move in self._pseudo_moves_for_piece(board, r, c, piece):
                    if self._is_legal_step(board_list, move, player, gen_pos, currently_in_check):
                        moves.append(move)
        return moves

    def _is_repetition_or_fifty_move_draw(self, state: State) -> bool:
        if state.halfmove_clock >= self.max_halfmoves:
            return True
        if state.zobrist and state.history.count(state.zobrist) >= 3:
            return True
        return False

    def winning_line(self, state: State):
        return []

    def outcome(self, state: State):
        if self._find_general(state.board, 1) is None:
            return -1
        if self._find_general(state.board, -1) is None:
            return 1
        if self._is_repetition_or_fifty_move_draw(state):
            return 0
        if not self._has_legal_move(state.board, state.to_move):
            return -state.to_move
        return None

    def legal_moves(self, state: State) -> list[StepMove]:
        if self._find_general(state.board, 1) is None or self._find_general(state.board, -1) is None:
            return []
        if self._is_repetition_or_fifty_move_draw(state):
            return []
        return self._generate_legal_moves(state.board, state.to_move)

    def apply_trusted_move(self, state: State, move: StepMove) -> State:
        """Fast state transition for a move already chosen from `legal_moves(state)`."""
        fr, fc, tr, tc = move
        from_idx = fr * 9 + fc
        to_idx = tr * 9 + tc
        piece = state.board[from_idx]
        target = state.board[to_idx]
        player = state.to_move

        board_list = list(state.board)
        board_list[from_idx] = 0
        board_list[to_idx] = piece

        base_zobrist = state.zobrist or self.compute_zobrist(state.board, player)
        next_zobrist = (
            base_zobrist
            ^ _ZOBRIST_TABLE[piece][from_idx]
            ^ _ZOBRIST_TABLE[piece][to_idx]
            ^ _ZOBRIST_TURN
        )
        if target != 0:
            next_zobrist ^= _ZOBRIST_TABLE[target][to_idx]

        next_clock = 0 if target != 0 else (state.halfmove_clock + 1)
        base_history = state.history if state.history else (base_zobrist,)
        return State(
            board=tuple(board_list),
            to_move=-player,
            last_move=move,
            halfmove_clock=next_clock,
            zobrist=next_zobrist,
            history=base_history + (next_zobrist,),
        )

    def apply_move(self, state: State, move) -> State:
        if (
            not isinstance(move, (tuple, list))
            or len(move) != 4
            or any(type(v) is not int for v in move)
        ):
            raise ValueError("Xiangqi move must contain four integer coordinates (from_r, from_c, to_r, to_c)")
        fr, fc, tr, tc = move
        if not (0 <= fr < 10 and 0 <= fc < 9 and 0 <= tr < 10 and 0 <= tc < 9):
            raise ValueError("Move coordinates are outside the 9x10 board")
        if (
            self._find_general(state.board, 1) is None
            or self._find_general(state.board, -1) is None
            or self._is_repetition_or_fifty_move_draw(state)
        ):
            raise ValueError("Game has already ended")

        from_idx = fr * 9 + fc
        to_idx = tr * 9 + tc
        piece = state.board[from_idx]
        player = state.to_move
        if piece * player <= 0:
            raise ValueError("Source intersection does not contain a piece of the side to move")
        target = state.board[to_idx]
        if target * player > 0:
            raise ValueError("Cannot capture own piece")

        step = (fr, fc, tr, tc)
        if step not in set(self._pseudo_moves_for_piece(state.board, fr, fc, piece)):
            raise ValueError(f"Illegal piece movement: {step}")

        board_list = list(state.board)
        board_list[from_idx] = 0
        board_list[to_idx] = piece
        if self.is_in_check(board_list, player):
            raise ValueError("Move leaves general in check or causes flying general")

        base_zobrist = state.zobrist or self.compute_zobrist(state.board, player)
        next_zobrist = base_zobrist ^ _ZOBRIST_TABLE[piece][from_idx] ^ _ZOBRIST_TABLE[piece][to_idx] ^ _ZOBRIST_TURN
        if target != 0:
            next_zobrist ^= _ZOBRIST_TABLE[target][to_idx]

        next_clock = 0 if target != 0 else (state.halfmove_clock + 1)
        base_history = state.history if state.history else (base_zobrist,)
        next_history = base_history + (next_zobrist,)

        return State(
            board=tuple(board_list),
            to_move=-player,
            last_move=step,
            halfmove_clock=next_clock,
            zobrist=next_zobrist,
            history=next_history,
        )
