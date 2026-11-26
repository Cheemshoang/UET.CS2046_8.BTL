from src.games.xiangqi import (
    ADVISOR,
    CANNON,
    ELEPHANT,
    GENERAL,
    HORSE,
    ROOK,
    SOLDIER,
)

PIECE_VALUES = {
    GENERAL: 100_000,
    ROOK: 900,
    CANNON: 450,
    HORSE: 400,
    ADVISOR: 200,
    ELEPHANT: 200,
    SOLDIER: 100,
}


def _piece_positional_value(piece: int, row: int, col: int) -> int:
    player = 1 if piece > 0 else -1
    kind = abs(piece)
    base = PIECE_VALUES[kind]
    rel_row = row if player == 1 else (9 - row)
    center_bonus = (4 - abs(4 - col)) * 4

    if kind == SOLDIER:
        if rel_row <= 4:
            advancement = (4 - rel_row) * 20
            palace_proximity = 25 if (1 <= rel_row <= 3 and 3 <= col <= 5) else 0
            return 200 + advancement + center_bonus + palace_proximity
        return 100 + (6 - rel_row) * 5

    if kind == HORSE:
        forward_bonus = max(0, (7 - rel_row) * 6)
        rim_penalty = -15 if col in (0, 8) or rel_row in (0, 9) else 0
        return base + center_bonus * 2 + forward_bonus + rim_penalty

    if kind == ROOK:
        forward_bonus = 25 if rel_row <= 4 else 10
        return base + center_bonus + forward_bonus

    if kind == CANNON:
        return base + center_bonus

    return base


def evaluate(game, state) -> int:
    """Static evaluation of a Xiangqi state from `state.to_move`'s perspective."""
    total = 0
    board = state.board
    for idx, piece in enumerate(board):
        if piece == 0:
            continue
        r, c = divmod(idx, 9)
        val = _piece_positional_value(piece, r, c)
        if piece > 0:
            total += val
        else:
            total -= val
    if game.is_in_check(board, -state.to_move):
        total += state.to_move * 60
    return total * state.to_move


def move_priority(game, state, move) -> int:
    """Score a candidate move using MVV-LVA, checks, and positional gain."""
    fr, fc, tr, tc = move
    board = state.board
    attacker = board[fr * 9 + fc]
    victim = board[tr * 9 + tc]
    score = 0

    if victim != 0:
        victim_val = PIECE_VALUES[abs(victim)]
        attacker_val = PIECE_VALUES[abs(attacker)]
        score += 5000 + 10 * victim_val - (attacker_val // 10)

    pos_before = _piece_positional_value(attacker, fr, fc)
    pos_after = _piece_positional_value(attacker, tr, tc)
    score += (pos_after - pos_before) * 3

    if abs(attacker) in (ROOK, CANNON, HORSE):
        score += 20

    return score


def candidates(game, state, limit=16):
    legal = game.legal_moves(state)
    if not legal:
        return []
    scored = []
    board_list = list(state.board)
    enemy = -state.to_move
    for move in legal:
        prio = move_priority(game, state, move)
        fr, fc, tr, tc = move
        from_idx, to_idx = fr * 9 + fc, tr * 9 + tc
        saved_from, saved_to = board_list[from_idx], board_list[to_idx]
        board_list[from_idx] = 0
        board_list[to_idx] = saved_from
        if game.is_in_check(board_list, enemy):
            prio += 3000
        board_list[from_idx] = saved_from
        board_list[to_idx] = saved_to
        scored.append((prio, move))

    scored.sort(key=lambda item: (-item[0], item[1]))
    if limit is not None and limit > 0:
        return [m for _, m in scored[:limit]]
    return [m for _, m in scored]


def rollout_move_from_legal(game, state, legal, rng):
    """Fast heuristic rollout policy given precomputed `legal` moves."""
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    board = state.board
    best_captures = []
    best_cap_score = -1
    tactical = []

    for move in legal:
        fr, fc, tr, tc = move
        victim = board[tr * 9 + tc]
        attacker = board[fr * 9 + fc]
        if victim != 0:
            cap_score = 10 * PIECE_VALUES[abs(victim)] - (PIECE_VALUES[abs(attacker)] // 10)
            if cap_score > best_cap_score:
                best_cap_score = cap_score
                best_captures = [move]
            elif cap_score == best_cap_score:
                best_captures.append(move)
        else:
            pos_gain = _piece_positional_value(attacker, tr, tc) - _piece_positional_value(attacker, fr, fc)
            if pos_gain > 0:
                tactical.append(move)

    if best_captures and (best_cap_score >= 2000 or rng.random() < 0.8):
        return rng.choice(best_captures)
    if tactical and rng.random() < 0.7:
        return rng.choice(tactical)
    return rng.choice(legal)


def rollout_move(game, state, rng):
    """Fast heuristic rollout policy for Xiangqi MCTS simulations."""
    return rollout_move_from_legal(game, state, game.legal_moves(state), rng)
