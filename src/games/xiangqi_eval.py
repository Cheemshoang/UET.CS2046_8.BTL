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

    if kind in (HORSE, ROOK, CANNON):
        # Develop toward the central files and river instead of rewarding deep raids.
        development = min(3, max(0, 9 - rel_row)) * 12
        centrality = (4 - abs(4 - col)) * (12 if kind == HORSE else 8)
        rim_penalty = 20 if col in (0, 8) else 0
        return base + development + centrality - rim_penalty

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
    """Cheap material and central development score, also used for MCTS priors."""
    fr, fc, tr, tc = move
    piece = state.board[fr * 9 + fc]
    victim = state.board[tr * 9 + tc]
    gain = PIECE_VALUES[abs(victim)] if victim else 0
    development = (_piece_positional_value(piece, tr, tc)
                   - _piece_positional_value(piece, fr, fc))
    return gain + development


def _rank_moves(game, state, legal):
    """Check actual replies before rewarding captures or development."""
    ranked = []
    player = state.to_move
    for move in legal:
        child = game.apply_trusted_move(state, move)
        replies = game.legal_moves(child)
        if not replies:
            outcome = game.outcome(child)
            if outcome:
                rank = (2 if outcome == player else 0, True, 0, False)
            else:
                rank = (1, True, -evaluate(game, state), False)
        else:
            loss = 0
            loses_next = False
            for reply in replies:
                victim = child.board[reply[2] * 9 + reply[3]]
                response = game.apply_trusted_move(child, reply)
                if game.outcome(response) == -player:
                    loses_next = True
                if victim:
                    material_loss = PIECE_VALUES[abs(victim)]
                    recaptures = game.legal_moves(response)
                    if any(m[2:] == reply[2:] for m in recaptures):
                        attacker = child.board[reply[0] * 9 + reply[1]]
                        material_loss -= PIECE_VALUES[abs(attacker)]
                    # shortcut: one direct recapture, use full exchange search for longer combinations.
                    loss = max(loss, material_loss)
            score = move_priority(game, state, move) - loss
            rank = (1, not loses_next, score, game.is_in_check(child.board, -player))
        ranked.append((rank, move))
    ranked.sort(key=lambda row: (tuple(-v for v in row[0]), row[1]))
    return ranked


def candidates(game, state, limit=16):
    legal = game.legal_moves(state)
    if not legal:
        return []
    ranked = _rank_moves(game, state, legal)
    wins = [move for rank, move in ranked if rank[0] == 2]
    if wins:
        return wins
    if game.is_in_check(state.board, state.to_move):
        return [move for _, move in ranked]
    return [move for _, move in ranked[:limit]] if limit and limit > 0 else [move for _, move in ranked]


def rollout_move_from_legal(game, state, legal, rng):
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]
    wins = [move for move in legal if game.outcome(game.apply_trusted_move(state, move)) == state.to_move]
    if wins:
        return rng.choice(wins)
    if game.is_in_check(state.board, state.to_move):
        shortlist = legal
    else:
        # shortcut: inspect replies for six rollout candidates, expand this if tactical tests expose misses.
        shortlist = sorted(legal, key=lambda move: (-move_priority(game, state, move), move))[:6]
    ranked = _rank_moves(game, state, shortlist)
    best = ranked[0][0]
    if best[0] == 2:
        return rng.choice([move for rank, move in ranked if rank[0] == 2])
    # Preserve variety only among equally safe moves with the best material/development score.
    choices = [move for rank, move in ranked if rank[:3] == best[:3]][:3]
    return rng.choice(choices)


def rollout_move(game, state, rng):
    return rollout_move_from_legal(game, state, game.legal_moves(state), rng)
