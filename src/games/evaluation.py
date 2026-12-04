from src.games.connect_n import DIRECTIONS

FIVE = 1_000_000
LIVE_FOUR = 100_000
DEAD_FOUR = 10_000
GAPPED_FOUR = 9_000
LIVE_THREE = 8_000
DEAD_THREE = 500
LIVE_TWO = 100
DEAD_TWO = 15


def _line_pattern_score(length: int, open_ends: int, gapped: bool, connect: int) -> int:
    if length >= connect:
        return FIVE
    if connect == 3:
        if open_ends == 0:
            return 0
        if length == 2:
            return 500 if open_ends == 2 else 50
        return 10 * open_ends
    # Gomoku (connect == 5)
    if length == 4:
        if open_ends == 2 and not gapped:
            return LIVE_FOUR
        if open_ends >= 1 or gapped:
            return GAPPED_FOUR if gapped else DEAD_FOUR
        return 0
    if length == 3:
        if open_ends == 2:
            return LIVE_THREE if not gapped else (LIVE_THREE * 3 // 4)
        if open_ends == 1:
            return DEAD_THREE
        return 0
    if length == 2:
        if open_ends == 2:
            return LIVE_TWO
        if open_ends == 1:
            return DEAD_TWO
        return 0
    return 0


def point_score(game, board, move, player):
    """Score tactical patterns created by placing `player` at `move`, without mutating `board`."""
    row, col = move
    size = game.size
    connect = game.connect
    score = 0
    live_threes = 0
    fours = 0
    for dr, dc in DIRECTIONS:
        neg_len = 0
        r, c = row - dr, col - dc
        while 0 <= r < size and 0 <= c < size and board[r * size + c] == player:
            neg_len += 1
            r -= dr
            c -= dc
        neg_open = int(0 <= r < size and 0 <= c < size and board[r * size + c] == 0)
        neg_gap_len = 0
        neg_after_gap_open = 0
        if neg_open and connect == 5:
            gr, gc = r - dr, c - dc
            while 0 <= gr < size and 0 <= gc < size and board[gr * size + gc] == player:
                neg_gap_len += 1
                gr -= dr
                gc -= dc
            if neg_gap_len > 0:
                neg_after_gap_open = int(0 <= gr < size and 0 <= gc < size and board[gr * size + gc] == 0)

        pos_len = 0
        r, c = row + dr, col + dc
        while 0 <= r < size and 0 <= c < size and board[r * size + c] == player:
            pos_len += 1
            r += dr
            c += dc
        pos_open = int(0 <= r < size and 0 <= c < size and board[r * size + c] == 0)
        pos_gap_len = 0
        pos_after_gap_open = 0
        if pos_open and connect == 5:
            gr, gc = r + dr, c + dc
            while 0 <= gr < size and 0 <= gc < size and board[gr * size + gc] == player:
                pos_gap_len += 1
                gr += dr
                gc += dc
            if pos_gap_len > 0:
                pos_after_gap_open = int(0 <= gr < size and 0 <= gc < size and board[gr * size + gc] == 0)

        length = 1 + neg_len + pos_len
        open_ends = neg_open + pos_open
        if length >= connect:
            return FIVE

        dir_score = _line_pattern_score(length, open_ends, False, connect)
        if connect == 5:
            if neg_gap_len > 0:
                g_len = min(4, length + neg_gap_len)
                gap_open_ends = neg_after_gap_open + pos_open
                dir_score = max(dir_score, _line_pattern_score(g_len, gap_open_ends, True, connect))
            if pos_gap_len > 0:
                g_len = min(4, length + pos_gap_len)
                gap_open_ends = neg_open + pos_after_gap_open
                dir_score = max(dir_score, _line_pattern_score(g_len, gap_open_ends, True, connect))

        if dir_score >= DEAD_FOUR:
            fours += 1
        elif dir_score >= (LIVE_THREE * 3 // 4):
            live_threes += 1
        score += dir_score

    if connect == 5:
        if fours >= 2 or (fours >= 1 and live_threes >= 1):
            score += LIVE_FOUR // 2
        elif live_threes >= 2:
            score += DEAD_FOUR * 2
    return score


def winning_cells(game, stones, occupied):
    """Empty squares that complete a five, including internal gaps."""
    result = 0
    size = game.size
    top_rows = (1 << (size * (size - 4))) - 1
    for step, starts in ((1, game._horiz_mask), (size, top_rows),
                         (size + 1, game._horiz_mask & top_rows),
                         (size - 1, game._anti_mask)):
        for gap in range(5):
            matching = starts
            for offset in range(5):
                if offset != gap:
                    matching &= stones >> (offset * step)
            result |= matching << (gap * step)
    return result & ~occupied & ((1 << (size * size)) - 1)


def candidates(game, state, limit=8, radius=1):
    if getattr(game, "name", "") == "xiangqi":
        from src.games.xiangqi_eval import candidates as xiangqi_candidates
        return xiangqi_candidates(game, state, limit)

    board = state.board
    size = game.size
    if not any(board):
        return [(size // 2, size // 2)]

    nearby = set()
    for i, stone in enumerate(board):
        if stone:
            row, col = divmod(i, size)
            for r in range(max(0, row - radius), min(size, row + radius + 1)):
                for c in range(max(0, col - radius), min(size, col + radius + 1)):
                    if not board[r * size + c]:
                        nearby.add((r, c))

    if not nearby and radius < 2:
        return game.legal_moves(state)[:limit]

    scored = [
        (
            point_score(game, board, m, state.to_move),
            point_score(game, board, m, -state.to_move),
            m,
        )
        for m in sorted(nearby)
    ]

    # 1. Immediate winning FIVE moves
    wins = [m for attack, _, m in scored if attack >= FIVE]
    if wins:
        return wins

    # 2. Must-block opponent FIVE threats
    blocks = [m for _, defense, m in scored if defense >= FIVE]
    if blocks:
        return blocks

    black, white = game.to_bitboards(board)
    own, enemy = (black, white) if state.to_move == 1 else (white, black)
    occupied = own | enemy
    ranked = []
    forks = []
    defenses = []
    for attack, defense, move in scored:
        bit = 1 << (move[0] * size + move[1])
        # Only a four or stronger can create an immediate winning reply.
        attacking = (winning_cells(game, own | bit, occupied | bit).bit_count()
                     if attack >= GAPPED_FOUR else 0)
        defending = (winning_cells(game, enemy | bit, occupied | bit).bit_count()
                     if defense >= GAPPED_FOUR else 0)
        if attacking >= 2:
            forks.append(move)
        if defending >= 2:
            defenses.append(move)
        ranked.append((attacking > 0, 11 * attack + 10 * defense, move))
    if forks:
        return forks
    ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))
    # Preserve all fork defenses even under a small cap.
    priority = set(defenses)
    ordered = defenses + [move for _, _, move in ranked if move not in priority]
    return ordered[:max(limit, len(defenses))]



def evaluate(game, state):
    """Evaluate board patterns with tempo weight from `state.to_move`'s perspective."""
    if getattr(game, "name", "") == "xiangqi":
        from src.games.xiangqi_eval import evaluate as xiangqi_evaluate
        return xiangqi_evaluate(game, state)

    total = 0
    size, board = game.size, state.board
    connect = game.connect
    to_move = state.to_move
    for i, player in enumerate(board):
        if not player:
            continue
        row, col = divmod(i, size)
        for dr, dc in DIRECTIONS:
            before_r, before_c = row - dr, col - dc
            before_inside = 0 <= before_r < size and 0 <= before_c < size
            if before_inside and board[before_r * size + before_c] == player:
                continue
            length, r, c = 0, row, col
            while 0 <= r < size and 0 <= c < size and board[r * size + c] == player:
                length += 1
                r, c = r + dr, c + dc
            open_before = int(before_inside and board[before_r * size + before_c] == 0)
            open_after = int(0 <= r < size and 0 <= c < size and board[r * size + c] == 0)
            open_ends = open_before + open_after

            gapped = False
            eff_length = length
            if connect == 5 and open_after and length < 4:
                gr, gc = r + dr, c + dc
                gap_run = 0
                while 0 <= gr < size and 0 <= gc < size and board[gr * size + gc] == player:
                    gap_run += 1
                    gr += dr
                    gc += dc
                if gap_run > 0:
                    gapped = True
                    eff_length = min(4, length + gap_run)
                    open_after_gap = int(0 <= gr < size and 0 <= gc < size and board[gr * size + gc] == 0)
                    open_ends = open_before + open_after_gap

            if open_ends or eff_length >= connect:
                pat_score = _line_pattern_score(eff_length, open_ends, gapped, connect)
                # Tempo bonus: player to move acts first on existing threats
                if player == to_move:
                    if pat_score >= GAPPED_FOUR:
                        pat_score = FIVE // 2
                    elif pat_score >= (LIVE_THREE * 3 // 4):
                        pat_score = pat_score * 2
                total += player * pat_score
    return total * to_move
