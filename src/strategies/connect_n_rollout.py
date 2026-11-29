"""ConnectN policies used during MCTS simulations."""
from functools import lru_cache

from src.contracts import State
from src.games.evaluation import FIVE, LIVE_FOUR, point_score


_LINES = (7, 56, 448, 73, 146, 292, 273, 84)


def _wins(stones, empty):
    return [i for i in empty if any((stones | (1 << i)) & line == line for line in _LINES)]


def _forks(stones, empty):
    return [i for i in empty if len(_wins(stones | (1 << i), empty - {i})) >= 2]


@lru_cache(maxsize=8192)
def tic_choices(own, enemy):
    empty = {i for i in range(9) if not (own | enemy) & (1 << i)}
    for group in (_wins(own, empty), _wins(enemy, empty)):
        if group:
            return sorted(group)
    forks = _forks(own, empty)
    if forks:
        return sorted(forks)
    threats = _forks(enemy, empty)
    if len(threats) == 1:
        return threats
    if threats:
        ranks = {}
        for i in empty:
            remaining = empty - {i}
            replies = _wins(own | (1 << i), remaining)
            forks_after = _forks(enemy, remaining)
            forces_safe_reply = bool(replies) and not set(replies).intersection(forks_after)
            ranks[i] = (forces_safe_reply, -len(forks_after))
        return sorted(i for i in ranks if ranks[i] == max(ranks.values()))
    opposite = [i for i in (0, 2, 6, 8) if i in empty and enemy & (1 << (8-i))]
    return sorted(({4} & empty) or opposite or ({0, 2, 6, 8} & empty) or empty)


def _add_neighbors(board, size, index, nearby):
    row, col = divmod(index, size)
    for r in range(max(0, row-1), min(size, row+2)):
        for c in range(max(0, col-1), min(size, col+2)):
            i = r * size + c
            if not board[i]:
                nearby.add(i)


@lru_cache(maxsize=225)
def _line_mask(size, i):
    row, col = divmod(i, size)
    return sum(1 << (r * size + c) for r in range(size) for c in range(size)
               if r == row or c == col or abs(row-r) == abs(col-c))


def gomoku_move(game, board, nearby, stones, player, rng, cache=None):
    if cache is None:
        cache = {}
    scored = []
    for i in sorted(nearby):
        # point_score reads only the four lines passing through this cell.
        mask = _line_mask(game.size, i)
        key = (i, stones[1] & mask, stones[-1] & mask)
        scores = cache.get(key)
        if scores is None:
            move = divmod(i, game.size)
            scores = (point_score(game, board, move, 1), point_score(game, board, move, -1))
            cache[key] = scores
        attack, defense = scores if player == 1 else reversed(scores)
        scored.append((i, attack, defense))
    for column, side in ((1, player), (2, -player)):
        wins = [row[0] for row in scored if row[column] >= FIVE
                and game.bitboard_has_won(stones[side] | (1 << row[0]))]
        if wins:
            return rng.choice(wins)
    for column in (1, 2):
        urgent = [row[0] for row in scored if row[column] >= LIVE_FOUR]
        if urgent:
            return rng.choice(urgent)
    ranked = sorted(scored, key=lambda row: -(11 * row[1] + 10 * row[2]))[:5]
    return rng.choices([i for i, _, _ in ranked],
                       weights=[10 + 11*a + 10*d for _, a, d in ranked])[0]


def heuristic_rollout(game, state, rng, limit, cutoff):
    board = list(state.board)
    black, white = game.to_bitboards(board)
    stones = {1: black, -1: white}
    player = state.to_move
    empty = board.count(0)
    cache = {}
    nearby = set()
    if game.size != 3:
        for i, piece in enumerate(board):
            if piece:
                _add_neighbors(board, game.size, i, nearby)
        if not nearby:
            nearby.add(len(board) // 2)
    for _ in range(min(limit, empty)):
        if game.size == 3:
            i = rng.choice(tic_choices(stones[player], stones[-player]))
        else:
            i = gomoku_move(game, board, nearby, stones, player, rng, cache)
        board[i] = player
        stones[player] |= 1 << i
        if game.bitboard_has_won(stones[player]):
            return player
        empty -= 1
        if not empty:
            return 0
        if game.size != 3:
            nearby.remove(i)
            _add_neighbors(board, game.size, i, nearby)
        player = -player
    return cutoff(State(tuple(board), player, divmod(i, game.size)))
