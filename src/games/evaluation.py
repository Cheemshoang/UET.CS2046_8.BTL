from src.games.connect_n import DIRECTIONS


def point_score(game, board, move, player):
    """Score runs created by a hypothetical stone, without changing the board."""
    row, col = move
    score = 0
    for dr, dc in DIRECTIONS:
        length, open_ends = 1, 0
        for sign in (-1, 1):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < game.size and 0 <= c < game.size:
                stone = board[r * game.size + c]
                if stone != player:
                    open_ends += stone == 0
                    break
                length += 1
                r, c = r + sign * dr, c + sign * dc
        if length >= game.connect:
            return 1_000_000
        if open_ends:
            score += (1, 4, 40, 500, 10_000)[min(length, 4)] * open_ends
    return score


def nearby_moves(game, board):
    if not any(board):
        return [(game.size // 2, game.size // 2)]
    nearby = set()
    for i, stone in enumerate(board):
        if stone:
            row, col = divmod(i, game.size)
            for r in range(max(0, row - 1), min(game.size, row + 2)):
                for c in range(max(0, col - 1), min(game.size, col + 2)):
                    if not board[r * game.size + c]:
                        nearby.add((r, c))
    return sorted(nearby)


def heuristic_move(game, board, player, rng):
    scored = [(point_score(game, board, move, player),
               point_score(game, board, move, -player), move)
              for move in nearby_moves(game, board)]
    wins = [move for attack, _, move in scored if attack >= 1_000_000]
    if wins:
        return rng.choice(wins)
    blocks = [move for _, defense, move in scored if defense >= 1_000_000]
    if blocks:
        return rng.choice(blocks)
    best = max(attack + defense for attack, defense, _ in scored)
    return rng.choice([move for attack, defense, move in scored if attack + defense == best])


def candidates(game, state, limit):
    if not any(state.board):
        return [(game.size // 2, game.size // 2)]
    scored = [(point_score(game, state.board, m, state.to_move),
               point_score(game, state.board, m, -state.to_move), m)
              for m in nearby_moves(game, state.board)]
    wins = [m for attack, _, m in scored if attack >= 1_000_000]
    if wins:
        return wins
    blocks = [m for _, defense, m in scored if defense >= 1_000_000]
    if blocks:
        return blocks
    scored.sort(key=lambda item: -(item[0] + item[1]))
    # shortcut: local top-k moves prune legal branches, use exhaustive search for guarantees.
    return [m for _, _, m in scored[:limit]]


def evaluate(game, state):
    """Contiguous runs with open ends, from the current player's perspective."""
    total = 0
    size, board = game.size, state.board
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
            open_ends = int(before_inside and board[before_r * size + before_c] == 0)
            open_ends += int(0 <= r < size and 0 <= c < size and board[r * size + c] == 0)
            if open_ends:
                total += player * (1, 4, 40, 500, 10_000)[min(length, 4)] * open_ends
    return total * state.to_move
