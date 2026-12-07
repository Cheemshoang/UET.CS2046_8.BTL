from src.games.xiangqi import (
    ADVISOR,
    CANNON,
    DIAGONAL,
    ELEPHANT,
    GENERAL,
    HORSE,
    HORSE_DELTAS,
    ORTHOGONAL,
    ROOK,
    SOLDIER,
    _in_own_half,
    _in_palace,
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
    """Rank legal moves by immediate mate, static exchange safety across own pieces, and development."""
    ranked = []
    player = state.to_move
    enemy = -player
    board_list = list(state.board)
    enemy_gen = game._find_general(board_list, enemy)
    witness = game._first_legal_move_on_list(board_list, enemy, enemy_gen)

    for move in legal:
        fr, fc, tr, tc = move
        from_idx = fr * 9 + fc
        to_idx = tr * 9 + tc
        piece = board_list[from_idx]
        captured = board_list[to_idx]

        board_list[from_idx] = 0
        board_list[to_idx] = piece

        if abs(captured) == GENERAL:
            rank = (2, True, 0, True)
        else:
            gives_check = game.is_in_check(board_list, enemy, gen_pos=enemy_gen)
            enemy_has_move = False
            if gives_check:
                enemy_has_move = game._has_legal_move_on_list(board_list, enemy, enemy_gen, True)
            else:
                if witness is not None:
                    wfr, wfc, wtr, wtc = witness
                    w_piece = board_list[wfr * 9 + wfc]
                    if w_piece * enemy > 0 and board_list[wtr * 9 + wtc] * enemy <= 0:
                        if witness in game._pseudo_moves_for_piece(board_list, wfr, wfc, w_piece):
                            if game._is_legal_step(board_list, witness, enemy, enemy_gen, False):
                                enemy_has_move = True
                if not enemy_has_move:
                    new_witness = game._first_legal_move_on_list(board_list, enemy, enemy_gen, False)
                    if new_witness is not None:
                        witness = new_witness
                        enemy_has_move = True

            if not enemy_has_move:
                next_clock = 0 if captured != 0 else (state.halfmove_clock + 1)
                if next_clock >= game.max_halfmoves:
                    rank = (1, True, -evaluate(game, state), False)
                else:
                    rank = (2, True, 0, gives_check)
            else:
                loss = 0
                for idx, sq in enumerate(board_list):
                    if sq * player > 0 and abs(sq) != GENERAL:
                        r, c = divmod(idx, 9)
                        att = _min_attacker_value(board_list, r, c, enemy)
                        if att > 0:
                            v_victim = PIECE_VALUES[abs(sq)]
                            dfn = _min_attacker_value(board_list, r, c, player, exclude_idx=idx)
                            material_loss = v_victim if dfn == 0 else max(0, v_victim - att)
                            if material_loss > loss:
                                loss = material_loss
                score = move_priority(game, state, move) - loss
                rank = (1, True, score, gives_check)

        board_list[from_idx] = piece
        board_list[to_idx] = captured
        ranked.append((rank, move))

    ranked.sort(key=lambda row: (tuple(-int(v) for v in row[0]), row[1]))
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


def find_immediate_wins(game, state, legal_moves=None) -> list:
    """Return all 1-ply terminal winning moves (checkmate or stalemate) using an O(1) cached reply witness."""
    legal = game.legal_moves(state) if legal_moves is None else legal_moves
    if not legal:
        return []
    player = state.to_move
    enemy = -player
    board_list = list(state.board)
    enemy_gen = game._find_general(board_list, enemy)
    if enemy_gen is None:
        return list(legal)
    witness = game._first_legal_move_on_list(board_list, enemy, enemy_gen)

    wins = []
    for move in legal:
        fr, fc, tr, tc = move
        from_idx = fr * 9 + fc
        to_idx = tr * 9 + tc
        piece = board_list[from_idx]
        captured = board_list[to_idx]

        board_list[from_idx] = 0
        board_list[to_idx] = piece

        if abs(captured) == GENERAL:
            wins.append(move)
        else:
            gives_check = game.is_in_check(board_list, enemy, gen_pos=enemy_gen)
            enemy_has_move = False
            if gives_check:
                enemy_has_move = game._has_legal_move_on_list(board_list, enemy, enemy_gen, True)
            else:
                if witness is not None:
                    wfr, wfc, wtr, wtc = witness
                    w_piece = board_list[wfr * 9 + wfc]
                    if w_piece * enemy > 0 and board_list[wtr * 9 + wtc] * enemy <= 0:
                        if witness in game._pseudo_moves_for_piece(board_list, wfr, wfc, w_piece):
                            if game._is_legal_step(board_list, witness, enemy, enemy_gen, False):
                                enemy_has_move = True
                if not enemy_has_move:
                    new_witness = game._first_legal_move_on_list(board_list, enemy, enemy_gen, False)
                    if new_witness is not None:
                        witness = new_witness
                        enemy_has_move = True
            if not enemy_has_move:
                next_clock = 0 if captured != 0 else (state.halfmove_clock + 1)
                if next_clock < game.max_halfmoves:
                    wins.append(move)

        board_list[from_idx] = piece
        board_list[to_idx] = captured
    return wins


def _min_attacker_value(board, tr: int, tc: int, attacker_side: int, exclude_idx: int = -1) -> int:
    """Return the lowest PIECE_VALUES attacker of `attacker_side` targeting `(tr, tc)`, or 0 if none."""
    p = attacker_side
    p_soldier = p * SOLDIER
    forward = -1 if p == 1 else 1
    sr = tr - forward
    if 0 <= sr < 10:
        idx = sr * 9 + tc
        if idx != exclude_idx and board[idx] == p_soldier:
            return 100
    if not _in_own_half(tr, p):
        if tc > 0:
            idx = tr * 9 + tc - 1
            if idx != exclude_idx and board[idx] == p_soldier:
                return 100
        if tc < 8:
            idx = tr * 9 + tc + 1
            if idx != exclude_idx and board[idx] == p_soldier:
                return 100

    if _in_palace(tr, tc, p):
        p_advisor = p * ADVISOR
        for dr, dc in DIAGONAL:
            nr, nc = tr + dr, tc + dc
            if _in_palace(nr, nc, p):
                idx = nr * 9 + nc
                if idx != exclude_idx and board[idx] == p_advisor:
                    return 200

    if _in_own_half(tr, p):
        p_elephant = p * ELEPHANT
        for dr, dc in DIAGONAL:
            nr, nc = tr + 2 * dr, tc + 2 * dc
            if 0 <= nr < 10 and 0 <= nc < 9 and _in_own_half(nr, p):
                if board[(tr + dr) * 9 + (tc + dc)] == 0:
                    idx = nr * 9 + nc
                    if idx != exclude_idx and board[idx] == p_elephant:
                        return 200

    p_horse = p * HORSE
    for dr, dc, leg_dr, leg_dc in HORSE_DELTAS:
        hr, hc = tr - dr, tc - dc
        if 0 <= hr < 10 and 0 <= hc < 9:
            idx = hr * 9 + hc
            if idx != exclude_idx and board[idx] == p_horse:
                if board[(hr + leg_dr) * 9 + (hc + leg_dc)] == 0:
                    return 400

    best = 1_000_000
    p_rook = p * ROOK
    p_cannon = p * CANNON
    p_gen = p * GENERAL
    for dr, dc in ORTHOGONAL:
        screens = 0
        r, c = tr + dr, tc + dc
        steps = 1
        while 0 <= r < 10 and 0 <= c < 9:
            idx = r * 9 + c
            sq = board[idx]
            if sq != 0:
                if screens == 0:
                    if idx != exclude_idx:
                        if sq == p_rook:
                            if 900 < best:
                                best = 900
                        elif sq == p_gen and steps == 1 and _in_palace(tr, tc, p):
                            if 100_000 < best:
                                best = 100_000
                    screens = 1
                else:
                    if idx != exclude_idx and sq == p_cannon:
                        return 450
                    break
            r += dr
            c += dc
            steps += 1
    return 0 if best == 1_000_000 else best


def rollout_move_from_legal(game, state, legal, rng):
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    player = state.to_move
    enemy = -player
    board_list = list(state.board)
    enemy_gen = game._find_general(board_list, enemy)
    witness = game._first_legal_move_on_list(board_list, enemy, enemy_gen)

    wins = []
    checks_map = {}
    for move in legal:
        fr, fc, tr, tc = move
        from_idx = fr * 9 + fc
        to_idx = tr * 9 + tc
        piece = board_list[from_idx]
        captured = board_list[to_idx]

        board_list[from_idx] = 0
        board_list[to_idx] = piece

        if abs(captured) == GENERAL:
            wins.append(move)
        else:
            gives_check = game.is_in_check(board_list, enemy, gen_pos=enemy_gen)
            checks_map[move] = gives_check
            if gives_check:
                if not game._has_legal_move_on_list(board_list, enemy, enemy_gen, True):
                    wins.append(move)
            else:
                witness_ok = False
                if witness is not None:
                    wfr, wfc, wtr, wtc = witness
                    w_piece = board_list[wfr * 9 + wfc]
                    if w_piece * enemy > 0 and board_list[wtr * 9 + wtc] * enemy <= 0:
                        if witness in game._pseudo_moves_for_piece(board_list, wfr, wfc, w_piece):
                            if game._is_legal_step(board_list, witness, enemy, enemy_gen, False):
                                witness_ok = True
                if not witness_ok:
                    new_witness = game._first_legal_move_on_list(board_list, enemy, enemy_gen, False)
                    if new_witness is None:
                        wins.append(move)
                    else:
                        witness = new_witness

        board_list[from_idx] = piece
        board_list[to_idx] = captured

    if wins:
        return rng.choice(wins)

    hanging_before = {}
    for idx, sq in enumerate(board_list):
        if sq * player > 0 and abs(sq) != GENERAL:
            r, c = divmod(idx, 9)
            att = _min_attacker_value(board_list, r, c, enemy)
            if att > 0:
                v_piece = PIECE_VALUES[abs(sq)]
                dfn = _min_attacker_value(board_list, r, c, player, exclude_idx=idx)
                exposure = v_piece if dfn == 0 else max(0, v_piece - att)
                if exposure > 0:
                    hanging_before[idx] = exposure

    candidates_by_ub = []
    for move in legal:
        from_idx = move[0] * 9 + move[1]
        ub = move_priority(game, state, move) + (hanging_before.get(from_idx, 0) // 2)
        candidates_by_ub.append((ub, checks_map.get(move, False), move))
    candidates_by_ub.sort(key=lambda row: (-row[0], -int(row[1]), row[2]))

    best_score = -1_000_000
    scored = []
    for ub, gives_check, move in candidates_by_ub:
        if ub < best_score:
            break
        fr, fc, tr, tc = move
        from_idx = fr * 9 + fc
        to_idx = tr * 9 + tc
        piece = board_list[from_idx]
        captured = board_list[to_idx]

        board_list[from_idx] = 0
        board_list[to_idx] = piece
        enemy_att = _min_attacker_value(board_list, tr, tc, enemy)
        if enemy_att == 0:
            loss = 0
        else:
            own_def = _min_attacker_value(board_list, tr, tc, player, exclude_idx=to_idx)
            v_piece = PIECE_VALUES[abs(piece)]
            loss = v_piece if own_def == 0 else max(0, v_piece - enemy_att)
        board_list[from_idx] = piece
        board_list[to_idx] = captured

        sc = ub - loss
        if sc > best_score:
            best_score = sc
        scored.append((sc, gives_check, move))

    scored.sort(key=lambda row: (-row[0], -int(row[1]), row[2]))
    best_score, best_check, _ = scored[0]
    choices = [move for sc, chk, move in scored if sc == best_score and chk == best_check][:3]
    return rng.choice(choices)


def rollout_move(game, state, rng):
    return rollout_move_from_legal(game, state, game.legal_moves(state), rng)
