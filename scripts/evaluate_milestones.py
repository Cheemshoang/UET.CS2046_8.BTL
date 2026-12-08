"""Shared NNUE checkpoint evaluation and side-balanced match helpers."""
from __future__ import annotations
import hashlib
import math
import os
from pathlib import Path
import random
import sys
import time
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.games.connect_n import ConnectN
from src.games.evaluation import evaluate as heuristic_evaluate
from src.games.xiangqi import Xiangqi
from src.strategies.mcts import MCTSAgent
from src.strategies.minimax import MinimaxAgent
GAME_SHORT = {'tic_tac_toe': 'ttt', 'gomoku': 'gomoku', 'xiangqi': 'xiangqi'}
ANCHOR_ELOS = {'tic_tac_toe': {'rand': 1000.0, 'pb': 1150.0, 'mid': 1200.0, 'ab': 1500.0}, 'gomoku': {'rand': 1000.0, 'pb': 1140.0, 'mid': 1350.0, 'ab': 1850.0}, 'xiangqi': {'rand': 1000.0, 'pb': 1075.0, 'mid': 1300.0, 'ab': 1595.0}}

def format_milestone_tag(hours: float) -> str:
    """Format hour value cleanly: 0.0 -> '0h', 0.5 -> '0.5h', 2.0 -> '2h', 24.0 -> '24h'."""
    if abs(hours - round(hours)) < 1e-09:
        return f'{int(round(hours))}h'
    return f'{hours:g}h'

def parse_milestone_hours(tag: str) -> float:
    """Parse milestone folder name like '0.5h' or '24h' into float hours for sorting."""
    clean = str(tag).strip().lower()
    if clean.endswith('h'):
        clean = clean[:-1]
    return float(clean)

def make_game(game_name: str):
    if game_name == 'tic_tac_toe':
        return ConnectN('tic_tac_toe', 3, 3)
    if game_name == 'gomoku':
        return ConnectN('gomoku', 15, 5)
    if game_name == 'xiangqi':
        return Xiangqi()
    raise ValueError(f'Unsupported game: {game_name}')

def fit_anchored_mle_elo(results: list[tuple[float, int, float]], prior_elo: float=1250.0) -> float:
    """Compute exact 1D Maximum-Likelihood Elo against fixed-Elo opponents via bisection.

    Args:
        results: list of `(points_scored, num_games, opponent_elo)`.
        prior_elo: weak virtual draw prior center (0.2 pts / 0.4 games) to keep 0%/100% scores finite.
    """
    obs = list(results) + [(0.2, 0.4, prior_elo)]
    target_wins = sum((w for w, _, _ in obs))
    lo, hi = (500.0, 2800.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        expected = 0.0
        for _, n_games, opp_elo in obs:
            expected += n_games / (1.0 + 10.0 ** ((opp_elo - mid) / 400.0))
        if expected < target_wins:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 1)

def fit_bradley_terry_elo(n: int, score_matrix: dict[tuple[int, int], float], games_matrix: dict[tuple[int, int], int], anchor_idx: int=0, anchor_elo: float=1000.0) -> list[float]:
    """Compute joint MLE Elo via Bradley-Terry minorization-maximization with weak Bayesian prior."""
    gamma = [1.0] * n
    prior_games = 0.4
    prior_win = 0.2
    for _ in range(400):
        new_gamma = list(gamma)
        for i in range(n):
            wins_i = 0.0
            denom_i = 0.0
            for j in range(n):
                if i == j:
                    continue
                n_ij = games_matrix.get((i, j), 0) + prior_games
                w_ij = score_matrix.get((i, j), 0.0) + prior_win
                wins_i += w_ij
                denom_i += n_ij / (gamma[i] + gamma[j])
            if denom_i > 0.0:
                new_gamma[i] = max(1e-06, wins_i / denom_i)
        scale = new_gamma[anchor_idx]
        gamma = [g / scale for g in new_gamma]
    return [round(anchor_elo + 400.0 * math.log10(g), 1) for g in gamma]

def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def _balanced_openings(game) -> list:
    st0 = game.initial_state()
    if game.name == 'tic_tac_toe':
        return [st0]
    if game.name == 'gomoku':
        pairs = [((7, 7), (7, 8)), ((6, 6), (7, 7)), ((7, 7), (6, 8)), ((7, 7), (5, 7)), ((6, 7), (8, 7)), ((7, 6), (6, 7))]
        return [game.apply_move(game.apply_move(st0, m1), m2) for m1, m2 in pairs]
    pairs = [((7, 1, 7, 4), (0, 1, 2, 2)), ((6, 4, 5, 4), (3, 4, 4, 4)), ((9, 2, 7, 4), (0, 7, 2, 6)), ((9, 1, 7, 2), (0, 1, 2, 2)), ((7, 7, 7, 4), (0, 7, 2, 6)), ((6, 2, 5, 2), (3, 6, 4, 6))]
    return [game.apply_move(game.apply_move(st0, m1), m2) for m1, m2 in pairs]

def play_balanced_series(game, bot_a, lim_a: dict, bot_b, lim_b: dict, games: int=4, seed: int=7000, max_plies_override: int | None=None, opening_offset: int=0) -> tuple[float, int, float]:
    """Play `games` side-balanced games between `bot_a` and `bot_b`.

    Returns:
        `(points_a, total_games, avg_ms_per_move_a)`
    """
    openings = _balanced_openings(game)
    default_max_plies = 9 if game.name == 'tic_tac_toe' else 80 if game.name == 'gomoku' else 90
    max_plies = max_plies_override if max_plies_override is not None else default_max_plies
    points_a = 0.0
    total_ms_a = 0.0
    moves_a = 0
    for idx in range(games):
        start_state = openings[(opening_offset + idx // 2) % len(openings)]
        a_is_p1 = idx % 2 == 0
        rng = random.Random(seed + idx * 17)
        state = start_state
        plies = 0 if game.name == 'tic_tac_toe' else 2
        while game.outcome(state) is None and plies < max_plies:
            legal = game.legal_moves(state)
            if not legal:
                break
            use_a = state.to_move == 1 and a_is_p1 or (state.to_move == -1 and (not a_is_p1))
            if use_a:
                t0 = time.perf_counter()
                dec = bot_a.select_move(state, legal, lim_a, rng)
                total_ms_a += (time.perf_counter() - t0) * 1000.0
                moves_a += 1
            else:
                dec = bot_b.select_move(state, legal, lim_b, rng)
            state = game.apply_move(state, dec.move)
            plies += 1
        out = game.outcome(state)
        if out is None and game.name == 'xiangqi':
            ev = heuristic_evaluate(game, state) * state.to_move
            if ev >= 400:
                out = 1
            elif ev <= -400:
                out = -1
            else:
                out = 0
        elif out is None and game.name == 'gomoku':
            ev = heuristic_evaluate(game, state) * state.to_move
            if ev >= 8000:
                out = 1
            elif ev <= -8000:
                out = -1
            else:
                out = 0
        if out is None or out == 0:
            points_a += 0.5
        elif out == 1 and a_is_p1 or (out == -1 and (not a_is_p1)):
            points_a += 1.0
    avg_ms_a = round(total_ms_a / max(1, moves_a), 1)
    return (points_a, games, avg_ms_a)

def _build_anchors(game, fast_live: bool=False) -> dict[str, tuple[object, dict, float]]:
    name = game.name
    elos = ANCHOR_ELOS[name]
    is_xq = name == 'xiangqi'
    cand = 16 if is_xq else 9 if name == 'tic_tac_toe' else 8
    ab_depth = 9 if name == 'tic_tac_toe' else 2
    if fast_live:
        rand_bot = MCTSAgent(game, c=1.414, uct_variant='standard', rollout_policy='random', max_rollout_steps=8 if is_xq else 64)
        mid_bot = MinimaxAgent(game, max_candidates=cand, alpha_beta=True, pvs=False, quiescence=False, eval_mode='heuristic', use_cpp=True)
        ab_bot = MinimaxAgent(game, max_candidates=cand, alpha_beta=True, pvs=False, quiescence=False, eval_mode='heuristic', use_cpp=True)
        mid_depth = 3 if name == 'tic_tac_toe' else 1
        return {'rand': (rand_bot, {'iterations': 32, 'timeout_seconds': 10.0}, elos['rand']), 'mid': (mid_bot, {'depth': mid_depth, 'timeout_seconds': 10.0}, elos['mid']), 'ab': (ab_bot, {'depth': ab_depth, 'timeout_seconds': 10.0}, elos['ab'])}
    rand_bot = MCTSAgent(game, c=1.414, uct_variant='standard', rollout_policy='random', max_rollout_steps=16 if is_xq else 200)
    pb_bot = MCTSAgent(game, c=1.414, uct_variant='progressive_bias', rollout_policy='heuristic', max_rollout_steps=10 if is_xq else 200)
    ab_bot = MinimaxAgent(game, max_candidates=cand, alpha_beta=True, pvs=False, quiescence=False, eval_mode='heuristic', use_cpp=True)
    return {'rand': (rand_bot, {'iterations': 64, 'timeout_seconds': 15.0}, elos['rand']), 'pb': (pb_bot, {'iterations': 64, 'timeout_seconds': 15.0}, elos['pb']), 'ab': (ab_bot, {'depth': ab_depth, 'timeout_seconds': 15.0}, elos['ab'])}

def _atomic_write_text(target: Path, content: str, retries: int=6):
    dst = Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.{time.time_ns()}.tmp')
    try:
        tmp.write_text(content, encoding='utf-8')
        last_err = None
        for attempt in range(retries):
            try:
                os.replace(tmp, dst)
                return
            except (OSError, PermissionError) as exc:
                last_err = exc
                time.sleep(0.05 * 2 ** attempt)
        if last_err is not None:
            raise last_err
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass

def discover_milestone_dirs(milestones_dir: Path) -> list[Path]:
    """Return sorted milestone subdirectories containing frozen weights or metadata."""
    milestones_dir = Path(milestones_dir)
    if not milestones_dir.is_dir():
        return []
    found = []
    for child in milestones_dir.iterdir():
        if not child.is_dir():
            continue
        try:
            hrs = parse_milestone_hours(child.name)
        except ValueError:
            continue
        found.append((hrs, child))
    found.sort(key=lambda pair: pair[0])
    return [p for _, p in found]

def milestone_weight_path(milestone_dir: Path, game_name: str) -> Path:
    return Path(milestone_dir) / f'nnue_{GAME_SHORT[game_name]}.nnue'

def _build_nnue_bot(game, milestone_dir: Path, fast_live: bool=False, pure_neural: bool=False):
    path = milestone_weight_path(milestone_dir, game.name)
    if not path.is_file():
        raise FileNotFoundError(path)
    cand = 16 if game.name == 'xiangqi' else 9 if game.name == 'tic_tac_toe' else 8
    bot = MinimaxAgent(game, max_candidates=cand, alpha_beta=True, pvs=True, quiescence=True, eval_mode='pure_nnue' if pure_neural else 'nnue', nnue_weights=str(path), use_cpp=True)
    return (bot, {'depth': 9 if game.name == 'tic_tac_toe' else 4, 'timeout_seconds': 15.0})
