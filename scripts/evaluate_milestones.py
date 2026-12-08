"""Milestone Checkpoint Evaluator & Cross-Milestone Elo Table Exporter.

Provides:
  1. Live milestone gauntlet evaluation called automatically by `scripts/train_league_rl.py`
     at exact training-hour milestones (`0h, 0.5h, 1h, 2h, 3h, 6h, 12h, 24h`).
  2. Standalone post-training cross-milestone Round-Robin tournament with joint
     Bradley-Terry MLE Elo anchored at `1000.0` (`MCTS Standard + Random (64 sims)`).
  3. Publication-ready CSV (`milestones_summary.csv`) and Markdown (`milestones_table.md`,
     `cross_milestone_elo.md`) exports formatted for the 5-page IEEE report.

Usage:
  python scripts/evaluate_milestones.py --milestones-dir runs/league_rl/milestones
  python scripts/evaluate_milestones.py --cross-milestone --games all --games-per-pair 4
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.verify_ttt import verify_policy_against_all_replies
from src.games.connect_n import ConnectN
from src.games.evaluation import evaluate as heuristic_evaluate
from src.games.xiangqi import Xiangqi
from src.neural.nnue import clear_nnue_cache
from src.neural.resnet import clear_resnet_cache
from src.strategies.mcts import MCTSAgent
from src.strategies.minimax import MinimaxAgent

GAME_SHORT = {
    "tic_tac_toe": "ttt",
    "gomoku": "gomoku",
    "xiangqi": "xiangqi",
}

# Calibrated reference Elos from the 8-engine Round-Robin benchmark (anchored at 1000.0 = MCTS Standard+Random 64 sims)
ANCHOR_ELOS = {
    "tic_tac_toe": {"rand": 1000.0, "pb": 1150.0, "mid": 1200.0, "ab": 1500.0},
    "gomoku": {"rand": 1000.0, "pb": 1140.0, "mid": 1350.0, "ab": 1850.0},
    "xiangqi": {"rand": 1000.0, "pb": 1075.0, "mid": 1300.0, "ab": 1595.0},
}

CSV_FIELDS = [
    "milestone",
    "target_hours",
    "actual_train_hours",
    "game",
    "generation",
    "game_train_min",
    "total_positions",
    "resnet_v_loss",
    "resnet_p_loss",
    "nnue_loss",
    "az_vs_uct_pct",
    "az_elo",
    "az_ms_per_move",
    "pvs_vs_ab_pct",
    "pvs_elo",
    "pvs_ms_per_move",
    "ttt_az_losses",
    "ttt_pvs_losses",
]


def format_milestone_tag(hours: float) -> str:
    """Format hour value cleanly: 0.0 -> '0h', 0.5 -> '0.5h', 2.0 -> '2h', 24.0 -> '24h'."""
    if abs(hours - round(hours)) < 1e-9:
        return f"{int(round(hours))}h"
    return f"{hours:g}h"


def parse_milestone_hours(tag: str) -> float:
    """Parse milestone folder name like '0.5h' or '24h' into float hours for sorting."""
    clean = str(tag).strip().lower()
    if clean.endswith("h"):
        clean = clean[:-1]
    return float(clean)


def make_game(game_name: str):
    if game_name == "tic_tac_toe":
        return ConnectN("tic_tac_toe", 3, 3)
    if game_name == "gomoku":
        return ConnectN("gomoku", 15, 5)
    if game_name == "xiangqi":
        return Xiangqi()
    raise ValueError(f"Unsupported game: {game_name}")


def milestone_weight_paths(milestone_dir: Path, game_name: str) -> tuple[Path, Path]:
    short = GAME_SHORT[game_name]
    return milestone_dir / f"resnet_{short}.pt", milestone_dir / f"nnue_{short}.nnue"


def fit_anchored_mle_elo(results: list[tuple[float, int, float]], prior_elo: float = 1250.0) -> float:
    """Compute exact 1D Maximum-Likelihood Elo against fixed-Elo opponents via bisection.

    Args:
        results: list of `(points_scored, num_games, opponent_elo)`.
        prior_elo: weak virtual draw prior center (0.2 pts / 0.4 games) to keep 0%/100% scores finite.
    """
    obs = list(results) + [(0.2, 0.4, prior_elo)]
    target_wins = sum(w for w, _, _ in obs)

    lo, hi = 500.0, 2800.0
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


def fit_bradley_terry_elo(
    n: int,
    score_matrix: dict[tuple[int, int], float],
    games_matrix: dict[tuple[int, int], int],
    anchor_idx: int = 0,
    anchor_elo: float = 1000.0,
) -> list[float]:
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
                new_gamma[i] = max(1e-6, wins_i / denom_i)
        scale = new_gamma[anchor_idx]
        gamma = [g / scale for g in new_gamma]

    return [round(anchor_elo + 400.0 * math.log10(g), 1) for g in gamma]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _balanced_openings(game) -> list:
    st0 = game.initial_state()
    if game.name == "tic_tac_toe":
        return [st0]
    if game.name == "gomoku":
        # 6 verified balanced 2-ply openings covering direct, diagonal, knight, and offset center responses
        pairs = [
            ((7, 7), (7, 8)),
            ((6, 6), (7, 7)),
            ((7, 7), (6, 8)),
            ((7, 7), (5, 7)),
            ((6, 7), (8, 7)),
            ((7, 6), (6, 7)),
        ]
        return [game.apply_move(game.apply_move(st0, m1), m2) for m1, m2 in pairs]
    # 6 verified classical balanced 2-ply Xiangqi openings (Central Cannon, Pawn, Elephant, Horse, Right Cannon, 3rd-File Pawn)
    pairs = [
        ((7, 1, 7, 4), (0, 1, 2, 2)),
        ((6, 4, 5, 4), (3, 4, 4, 4)),
        ((9, 2, 7, 4), (0, 7, 2, 6)),
        ((9, 1, 7, 2), (0, 1, 2, 2)),
        ((7, 7, 7, 4), (0, 7, 2, 6)),
        ((6, 2, 5, 2), (3, 6, 4, 6)),
    ]
    return [game.apply_move(game.apply_move(st0, m1), m2) for m1, m2 in pairs]


def play_balanced_series(
    game,
    bot_a,
    lim_a: dict,
    bot_b,
    lim_b: dict,
    games: int = 4,
    seed: int = 7000,
    max_plies_override: int | None = None,
    opening_offset: int = 0,
) -> tuple[float, int, float]:
    """Play `games` side-balanced games between `bot_a` and `bot_b`.

    Returns:
        `(points_a, total_games, avg_ms_per_move_a)`
    """
    openings = _balanced_openings(game)
    default_max_plies = 9 if game.name == "tic_tac_toe" else (80 if game.name == "gomoku" else 90)
    max_plies = max_plies_override if max_plies_override is not None else default_max_plies
    points_a = 0.0
    total_ms_a = 0.0
    moves_a = 0

    for idx in range(games):
        start_state = openings[(opening_offset + (idx // 2)) % len(openings)]
        a_is_p1 = (idx % 2 == 0)
        rng = random.Random(seed + idx * 17)
        state = start_state
        plies = 0 if game.name == "tic_tac_toe" else 2

        while game.outcome(state) is None and plies < max_plies:
            legal = game.legal_moves(state)
            if not legal:
                break
            use_a = (state.to_move == 1 and a_is_p1) or (state.to_move == -1 and not a_is_p1)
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
        if out is None and game.name == "xiangqi":
            ev = heuristic_evaluate(game, state) * state.to_move
            if ev >= 400:
                out = 1
            elif ev <= -400:
                out = -1
            else:
                out = 0
        elif out is None and game.name == "gomoku":
            ev = heuristic_evaluate(game, state) * state.to_move
            if ev >= 8000:
                out = 1
            elif ev <= -8000:
                out = -1
            else:
                out = 0

        if out is None or out == 0:
            points_a += 0.5
        elif (out == 1 and a_is_p1) or (out == -1 and not a_is_p1):
            points_a += 1.0

    avg_ms_a = round(total_ms_a / max(1, moves_a), 1)
    return points_a, games, avg_ms_a


def _build_anchors(game, fast_live: bool = False) -> dict[str, tuple[object, dict, float]]:
    name = game.name
    elos = ANCHOR_ELOS[name]
    is_xq = name == "xiangqi"
    cand = 16 if is_xq else (9 if name == "tic_tac_toe" else 8)
    ab_depth = 9 if name == "tic_tac_toe" else 2

    if fast_live:
        rand_bot = MCTSAgent(
            game,
            c=1.414,
            uct_variant="standard",
            rollout_policy="random",
            max_rollout_steps=8 if is_xq else 64,
        )
        mid_bot = MinimaxAgent(
            game,
            max_candidates=cand,
            alpha_beta=True,
            pvs=False,
            quiescence=False,
            eval_mode="heuristic",
            use_cpp=True,
        )
        ab_bot = MinimaxAgent(
            game,
            max_candidates=cand,
            alpha_beta=True,
            pvs=False,
            quiescence=False,
            eval_mode="heuristic",
            use_cpp=True,
        )
        mid_depth = 3 if name == "tic_tac_toe" else 1
        return {
            "rand": (rand_bot, {"iterations": 32, "timeout_seconds": 10.0}, elos["rand"]),
            "mid": (mid_bot, {"depth": mid_depth, "timeout_seconds": 10.0}, elos["mid"]),
            "ab": (ab_bot, {"depth": ab_depth, "timeout_seconds": 10.0}, elos["ab"]),
        }

    rand_bot = MCTSAgent(
        game,
        c=1.414,
        uct_variant="standard",
        rollout_policy="random",
        max_rollout_steps=16 if is_xq else 200,
    )
    pb_bot = MCTSAgent(
        game,
        c=1.414,
        uct_variant="progressive_bias",
        rollout_policy="heuristic",
        max_rollout_steps=10 if is_xq else 200,
    )
    ab_bot = MinimaxAgent(
        game,
        max_candidates=cand,
        alpha_beta=True,
        pvs=False,
        quiescence=False,
        eval_mode="heuristic",
        use_cpp=True,
    )
    return {
        "rand": (rand_bot, {"iterations": 64, "timeout_seconds": 15.0}, elos["rand"]),
        "pb": (pb_bot, {"iterations": 64, "timeout_seconds": 15.0}, elos["pb"]),
        "ab": (ab_bot, {"depth": ab_depth, "timeout_seconds": 15.0}, elos["ab"]),
    }


def _build_sota_bots(game, milestone_dir: Path, fast_live: bool = False, pure_neural: bool = False):
    name = game.name
    r_pt, n_pt = milestone_weight_paths(milestone_dir, name)
    is_xq = name == "xiangqi"
    cand = 16 if is_xq else (9 if name == "tic_tac_toe" else 8)
    if fast_live:
        az_iters = 24 if name == "tic_tac_toe" else 32
    else:
        az_iters = 48 if name == "tic_tac_toe" else 64
    pvs_depth = 9 if name == "tic_tac_toe" else 4

    az_bot = (
        MCTSAgent(
            game,
            c=1.5,
            uct_variant="gumbel",
            rollout_policy="resnet",
            weights_path=str(r_pt),
            gumbel_max_actions=16 if (is_xq and not fast_live) else 8,
            gumbel_scale=0.05 if name == "tic_tac_toe" else 0.08,
            pure_neural=pure_neural,
        )
        if r_pt.is_file()
        else None
    )
    if n_pt.is_file():
        if pure_neural:
            from src.neural.cpp_bridge import make_pure_nnue_pvs_agent
            pvs_bot = make_pure_nnue_pvs_agent(
                game,
                max_candidates=cand,
                quiescence=True,
                nnue_weights=str(n_pt),
            )
        else:
            pvs_bot = MinimaxAgent(
                game,
                max_candidates=cand,
                alpha_beta=True,
                pvs=True,
                quiescence=True,
                eval_mode="nnue",
                nnue_weights=str(n_pt),
                use_cpp=True,
            )
    else:
        pvs_bot = None
    az_lim = {"iterations": az_iters, "timeout_seconds": 15.0}
    pvs_lim = {"depth": pvs_depth, "timeout_seconds": 15.0}
    return az_bot, az_lim, pvs_bot, pvs_lim


def evaluate_single_milestone_gauntlet(
    milestone_dir: Path,
    games: list[str],
    games_per_anchor: int = 2,
    prev_rows_by_game: dict[str, dict] | None = None,
    prev_milestone_dir: Path | None = None,
    seed: int = 7000,
) -> dict:
    """Evaluate all frozen game checkpoints in `milestone_dir` against fast calibrated anchors (+ previous milestone)."""
    milestone_dir = Path(milestone_dir)
    meta_path = milestone_dir / "milestone_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    tag = meta.get("tag", milestone_dir.name)
    target_hours = float(meta.get("target_hours", parse_milestone_hours(tag)))
    actual_hours = float(meta.get("actual_train_hours", target_hours))
    per_game_meta = meta.get("games", {})

    clear_resnet_cache()
    clear_nnue_cache()

    rows = []
    rows_by_game = {}

    for g_idx, g_name in enumerate(games):
        r_pt, n_pt = milestone_weight_paths(milestone_dir, g_name)
        if not r_pt.is_file() and not n_pt.is_file():
            continue

        g_meta = per_game_meta.get(g_name, {})

        # Skip redundant TTT re-evaluation once 3x3 hits its 15m cap and stops advancing generations
        if (
            g_name == "tic_tac_toe"
            and prev_milestone_dir is not None
            and prev_rows_by_game
            and "tic_tac_toe" in prev_rows_by_game
            and int(prev_rows_by_game["tic_tac_toe"].get("generation", -1)) == int(g_meta.get("generation", -2))
        ):
            reused = dict(prev_rows_by_game["tic_tac_toe"])
            reused["milestone"] = tag
            reused["target_hours"] = round(target_hours, 6)
            reused["actual_train_hours"] = round(actual_hours, 4)
            rows.append(reused)
            rows_by_game[g_name] = reused
            continue

        game = make_game(g_name)
        anchors = _build_anchors(game, fast_live=True)
        az_bot, az_lim, pvs_bot, pvs_lim = _build_sota_bots(game, milestone_dir, fast_live=True)
        live_max_plies = 9 if g_name == "tic_tac_toe" else (60 if g_name == "gomoku" else 70)

        az_results = []
        pvs_results = []
        az_ms_samples = []
        pvs_ms_samples = []
        az_vs_uct_pts, az_vs_uct_games = 0.0, 0
        pvs_vs_ab_pts, pvs_vs_ab_games = 0.0, 0
        ttt_az_losses = ""
        ttt_pvs_losses = ""

        if g_name == "tic_tac_toe":
            if az_bot is not None:
                ver_az = verify_policy_against_all_replies(az_bot, az_lim, seed=42, game=game)
                ttt_az_losses = int(ver_az["total_terminal_losses"])
                pts, ng, ms = play_balanced_series(
                    game, az_bot, az_lim, anchors["rand"][0], anchors["rand"][1],
                    games=max(2, games_per_anchor), seed=seed + g_idx * 100, max_plies_override=live_max_plies,
                )
                az_results.append((pts, ng, anchors["rand"][2]))
                az_vs_uct_pts += pts
                az_vs_uct_games += ng
                az_ms_samples.append(ms)
                pts_ab, ng_ab, ms_ab = play_balanced_series(
                    game, az_bot, az_lim, anchors["ab"][0], anchors["ab"][1],
                    games=max(2, games_per_anchor), seed=seed + g_idx * 100 + 20, max_plies_override=live_max_plies,
                )
                az_results.append((pts_ab, ng_ab, anchors["ab"][2]))
                az_ms_samples.append(ms_ab)
            if pvs_bot is not None:
                ver_pvs = verify_policy_against_all_replies(pvs_bot, pvs_lim, seed=42, game=game)
                ttt_pvs_losses = int(ver_pvs["total_terminal_losses"])
                pts, ng, ms = play_balanced_series(
                    game, pvs_bot, pvs_lim, anchors["ab"][0], anchors["ab"][1],
                    games=max(2, games_per_anchor), seed=seed + g_idx * 100 + 40, max_plies_override=live_max_plies,
                )
                pvs_results.append((pts, ng, anchors["ab"][2]))
                pvs_vs_ab_pts += pts
                pvs_vs_ab_games += ng
                pvs_ms_samples.append(ms)
        else:
            for a_idx, a_key in enumerate(("rand", "mid", "ab")):
                anc_bot, anc_lim, anc_elo = anchors[a_key]
                if az_bot is not None:
                    pts, ng, ms = play_balanced_series(
                        game, az_bot, az_lim, anc_bot, anc_lim,
                        games=games_per_anchor, seed=seed + g_idx * 200 + a_idx * 30, max_plies_override=live_max_plies,
                    )
                    az_results.append((pts, ng, anc_elo))
                    az_ms_samples.append(ms)
                    if a_key in ("rand", "mid"):
                        az_vs_uct_pts += pts
                        az_vs_uct_games += ng
                if pvs_bot is not None:
                    pts, ng, ms = play_balanced_series(
                        game, pvs_bot, pvs_lim, anc_bot, anc_lim,
                        games=games_per_anchor, seed=seed + g_idx * 200 + a_idx * 30 + 15, max_plies_override=live_max_plies,
                    )
                    pvs_results.append((pts, ng, anc_elo))
                    pvs_ms_samples.append(ms)
                    if a_key == "ab":
                        pvs_vs_ab_pts += pts
                        pvs_vs_ab_games += ng

            # Direct calibration against previous milestone (prevents saturation at 100% vs weaker anchors)
            if prev_milestone_dir is not None and prev_rows_by_game and g_name in prev_rows_by_game:
                prev_row = prev_rows_by_game[g_name]
                p_az, p_az_lim, p_pvs, p_pvs_lim = _build_sota_bots(game, Path(prev_milestone_dir), fast_live=True)
                if az_bot is not None and p_az is not None and prev_row.get("az_elo"):
                    pts, ng, ms = play_balanced_series(
                        game, az_bot, az_lim, p_az, p_az_lim,
                        games=games_per_anchor, seed=seed + g_idx * 200 + 120, max_plies_override=live_max_plies,
                    )
                    az_results.append((pts, ng, float(prev_row["az_elo"])))
                    az_ms_samples.append(ms)
                if pvs_bot is not None and p_pvs is not None and prev_row.get("pvs_elo"):
                    pts, ng, ms = play_balanced_series(
                        game, pvs_bot, pvs_lim, p_pvs, p_pvs_lim,
                        games=games_per_anchor, seed=seed + g_idx * 200 + 150, max_plies_override=live_max_plies,
                    )
                    pvs_results.append((pts, ng, float(prev_row["pvs_elo"])))
                    pvs_ms_samples.append(ms)

        az_elo = fit_anchored_mle_elo(az_results) if az_results else 0.0
        pvs_elo = fit_anchored_mle_elo(pvs_results) if pvs_results else 0.0
        az_pct = round(100.0 * az_vs_uct_pts / max(1, az_vs_uct_games), 1)
        pvs_pct = round(100.0 * pvs_vs_ab_pts / max(1, pvs_vs_ab_games), 1)
        if g_name == "tic_tac_toe" and ttt_pvs_losses == 0:
            pvs_elo = max(pvs_elo, ANCHOR_ELOS["tic_tac_toe"]["ab"])

        game_sec = float(g_meta.get("game_train_seconds", 0.0))
        game_hours = (game_sec / 3600.0) if g_meta else target_hours
        row = {
            "milestone": tag,
            "target_hours": round(target_hours, 6),
            "actual_train_hours": round(game_hours, 4),
            "game": g_name,
            "generation": int(g_meta.get("generation", 0)),
            "game_train_min": round(game_sec / 60.0, 2),
            "total_positions": int(g_meta.get("total_positions", 0)),
            "resnet_v_loss": round(float(g_meta.get("resnet_v_loss", 0.0)), 4),
            "resnet_p_loss": round(float(g_meta.get("resnet_p_loss", 0.0)), 4),
            "nnue_loss": round(float(g_meta.get("nnue_loss", 0.0)), 4),
            "az_vs_uct_pct": az_pct,
            "az_elo": az_elo,
            "az_ms_per_move": round(sum(az_ms_samples) / max(1, len(az_ms_samples)), 1),
            "pvs_vs_ab_pct": pvs_pct,
            "pvs_elo": pvs_elo,
            "pvs_ms_per_move": round(sum(pvs_ms_samples) / max(1, len(pvs_ms_samples)), 1),
            "ttt_az_losses": ttt_az_losses,
            "ttt_pvs_losses": ttt_pvs_losses,
        }
        rows.append(row)
        rows_by_game[g_name] = row

    clear_resnet_cache()
    clear_nnue_cache()
    return {"milestone": tag, "rows": rows, "rows_by_game": rows_by_game}


def _atomic_write_text(target: Path, content: str, retries: int = 6):
    dst = Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        last_err = None
        for attempt in range(retries):
            try:
                os.replace(tmp, dst)
                return
            except (OSError, PermissionError) as exc:
                last_err = exc
                time.sleep(0.05 * (2 ** attempt))
        if last_err is not None:
            raise last_err
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_milestone_reports(summary_rows: list[dict], out_dir: Path) -> tuple[Path, Path]:
    """Export `milestones_summary.csv` and publication-ready `milestones_table.md` atomically."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate by (milestone, game), keeping latest entry, sorted chronologically
    dedup: dict[tuple[str, str], dict] = {}
    for row in summary_rows:
        dedup[(str(row["milestone"]), str(row["game"]))] = row
    ordered = sorted(
        dedup.values(),
        key=lambda r: (float(r.get("target_hours", parse_milestone_hours(r["milestone"]))), str(r["game"])),
    )

    csv_path = out_dir / "milestones_summary.csv"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for r in ordered:
        writer.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    _atomic_write_text(csv_path, buf.getvalue())

    md_lines = [
        "# League Self-Play RL — Milestone Progression & Elo Summary",
        "",
        "> Elo anchor: `1000.0` = `MCTS Standard + Random (64 sims)`.",
        "",
    ]

    # Compact combined IEEE Table if gomoku or xiangqi present
    milestones_seen = []
    seen_set = set()
    for r in ordered:
        m = r["milestone"]
        if m not in seen_set:
            seen_set.add(m)
            milestones_seen.append(m)

    by_mg = {(r["milestone"], r["game"]): r for r in ordered}
    has_gomoku = any(r["game"] == "gomoku" for r in ordered)
    has_xiangqi = any(r["game"] == "xiangqi" for r in ordered)

    if has_gomoku or has_xiangqi:
        md_lines.extend([
            "## Compact IEEE Paper Table (Gomoku & Xiangqi Progression)",
            "",
            "| Milestone | Dedicated GPU Time (Gomoku / Xiangqi) | Gomoku `Gumbel+ResNet` Elo | Gomoku `C++17 PVS+NNUE` Elo | Xiangqi `Gumbel+ResNet` Elo | Xiangqi `C++17 PVS+NNUE` Elo |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for m in milestones_seen:
            rg = by_mg.get((m, "gomoku"))
            rx = by_mg.get((m, "xiangqi"))
            if rg and rx:
                t_str = f"{rg['actual_train_hours']:.2f}h / {rx['actual_train_hours']:.2f}h"
            elif rg:
                t_str = f"{rg['actual_train_hours']:.2f}h / -"
            elif rx:
                t_str = f"- / {rx['actual_train_hours']:.2f}h"
            else:
                t_str = "-"
            g_az = f"{rg['az_elo']:.1f} ({rg['az_vs_uct_pct']:.0f}%)" if rg else "-"
            g_pvs = f"{rg['pvs_elo']:.1f} ({rg['pvs_vs_ab_pct']:.0f}%)" if rg else "-"
            x_az = f"{rx['az_elo']:.1f} ({rx['az_vs_uct_pct']:.0f}%)" if rx else "-"
            x_pvs = f"{rx['pvs_elo']:.1f} ({rx['pvs_vs_ab_pct']:.0f}%)" if rx else "-"
            md_lines.append(f"| `{m}` | {t_str} | {g_az} | {g_pvs} | {x_az} | {x_pvs} |")
        md_lines.append("")

    # Per-game detailed tables
    for g_name, title in (
        ("gomoku", "Gomoku (15x15)"),
        ("xiangqi", "Xiangqi (9x10)"),
        ("tic_tac_toe", "Tic-Tac-Toe (3x3)"),
    ):
        g_rows = [r for r in ordered if r["game"] == g_name]
        if not g_rows:
            continue
        md_lines.append(f"## {title}")
        md_lines.append("")
        if g_name == "tic_tac_toe":
            md_lines.extend([
                "| Milestone | Game Min | Gen | Positions | Loss (V / P / NNUE) | `Gumbel+ResNet` Losses (Oracle) | `Gumbel+ResNet` Elo | `PVS+NNUE` Losses (Oracle) |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in g_rows:
                losses = f"{r['resnet_v_loss']:.3f} / {r['resnet_p_loss']:.3f} / {r['nnue_loss']:.3f}"
                md_lines.append(
                    f"| `{r['milestone']}` | {r['game_train_min']:.1f}m | {r['generation']} | {r['total_positions']:,} | "
                    f"{losses} | {r['ttt_az_losses']} | {r['az_elo']:.1f} | {r['ttt_pvs_losses']} |"
                )
        else:
            md_lines.extend([
                "| Milestone | Dedicated Hours | Gen | Positions | Loss (V / P / NNUE) | `Gumbel+ResNet` vs UCT | `Gumbel+ResNet` Elo | `C++17 PVS+NNUE` vs AB | `C++17 PVS+NNUE` Elo |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in g_rows:
                losses = f"{r['resnet_v_loss']:.3f} / {r['resnet_p_loss']:.3f} / {r['nnue_loss']:.3f}"
                md_lines.append(
                    f"| `{r['milestone']}` | {r['actual_train_hours']:.2f}h | {r['generation']} | {r['total_positions']:,} | "
                    f"{losses} | {r['az_vs_uct_pct']:.1f}% | **{r['az_elo']:.1f}** | {r['pvs_vs_ab_pct']:.1f}% | **{r['pvs_elo']:.1f}** |"
                )
        md_lines.append("")

    md_path = out_dir / "milestones_table.md"
    _atomic_write_text(md_path, "\n".join(md_lines))
    return csv_path, md_path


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


_WORKER_CACHE: dict = {}


def _worker_get_game(game_name: str):
    key = ("game", game_name)
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = make_game(game_name)
    return _WORKER_CACHE[key]


def _worker_get_bot(game_name: str, spec: dict) -> tuple[object, dict]:
    kind = str(spec["kind"])
    m_dir_str = spec.get("milestone_dir")
    key = ("bot", game_name, kind, m_dir_str)
    if key in _WORKER_CACHE:
        return _WORKER_CACHE[key]

    game = _worker_get_game(game_name)
    if kind in ("rand", "pb", "ab"):
        anchors = _build_anchors(game, fast_live=False)
        for a_kind, (a_bot, a_lim, _) in anchors.items():
            _WORKER_CACHE[("bot", game_name, a_kind, None)] = (a_bot, a_lim)
        return _WORKER_CACHE[key]

    if not m_dir_str:
        raise ValueError(f"Missing milestone_dir for worker bot spec: {spec}")
    az_bot, az_lim, pvs_bot, pvs_lim = _build_sota_bots(game, Path(m_dir_str), fast_live=False)
    if az_bot is not None:
        _WORKER_CACHE[("bot", game_name, "az", m_dir_str)] = (az_bot, az_lim)
    if pvs_bot is not None:
        _WORKER_CACHE[("bot", game_name, "pvs", m_dir_str)] = (pvs_bot, pvs_lim)
    if key not in _WORKER_CACHE:
        raise FileNotFoundError(f"Could not construct bot for {game_name} with spec={spec}")
    return _WORKER_CACHE[key]


def _eval_cross_pair_worker(task: dict) -> tuple[int, int, float, int, float]:
    """Windows-safe top-level multiprocessing worker for a single tournament pairing."""
    g_name = str(task["game_name"])
    game = _worker_get_game(g_name)
    bot_i, lim_i = _worker_get_bot(g_name, task["spec_i"])
    bot_j, lim_j = _worker_get_bot(g_name, task["spec_j"])
    pts_i, ng, ms_i = play_balanced_series(
        game,
        bot_i,
        lim_i,
        bot_j,
        lim_j,
        games=int(task["games"]),
        seed=int(task["seed"]),
        opening_offset=int(task.get("opening_offset", 0)),
    )
    return int(task["i"]), int(task["j"]), float(pts_i), int(ng), float(ms_i)


def run_cross_milestone_tournament(
    milestones_dir: Path,
    games: list[str],
    games_per_pair: int = 4,
    out_dir: Path | None = None,
    seed: int = 12000,
    jobs: int = 1,
) -> Path:
    """Run a joint cross-milestone + anchor Round-Robin Bradley-Terry Elo tournament."""
    milestones_dir = Path(milestones_dir)
    out_dir = Path(out_dir) if out_dir is not None else milestones_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    m_dirs = discover_milestone_dirs(milestones_dir)
    if not m_dirs:
        raise FileNotFoundError(f"No milestone directories found under {milestones_dir}")
    jobs = max(1, int(jobs))

    summary_rows = []
    cross_md = [
        "# Cross-Milestone Bradley-Terry MLE Elo Tournament",
        "",
        f"- Milestones evaluated: {', '.join(f'`{d.name}`' for d in m_dirs)}",
        f"- Games per pairing: `{games_per_pair}` (side-balanced across 6 openings)",
        "- Elo Anchor: `1000.0` = `MCTS Standard + Random (64 sims)`",
        "",
    ]

    for g_idx, g_name in enumerate(games):
        valid_dirs = []
        for md in m_dirs:
            r_pt, n_pt = milestone_weight_paths(md, g_name)
            if r_pt.is_file() or n_pt.is_file():
                valid_dirs.append(md)
        if not valid_dirs:
            continue

        game = make_game(g_name)
        use_parallel = jobs > 1
        anchors = None if use_parallel else _build_anchors(game)

        # Build participant pool: (label, bot_or_None, lim_or_None, role, milestone_name, spec)
        pool: list[tuple[str, object, dict | None, str, str | None, dict]] = [
            (
                "Anchor: MCTS Standard + Random (64 sims)",
                None if use_parallel else anchors["rand"][0],
                None if use_parallel else anchors["rand"][1],
                "anchor",
                None,
                {"kind": "rand", "milestone_dir": None},
            ),
            (
                "Anchor: MCTS ProgBias + Heuristic (64 sims)",
                None if use_parallel else anchors["pb"][0],
                None if use_parallel else anchors["pb"][1],
                "anchor",
                None,
                {"kind": "pb", "milestone_dir": None},
            ),
            (
                "Anchor: Python Alpha-Beta + Heuristic",
                None if use_parallel else anchors["ab"][0],
                None if use_parallel else anchors["ab"][1],
                "anchor",
                None,
                {"kind": "ab", "milestone_dir": None},
            ),
        ]
        az_indices: dict[str, int] = {}
        pvs_indices: dict[str, int] = {}
        oracle_losses: dict[tuple[str, str], int] = {}
        oracle_sha_cache: dict[tuple[str, str], int] = {}

        for md in valid_dirs:
            r_pt, n_pt = milestone_weight_paths(md, g_name)
            az_bot = az_lim = pvs_bot = pvs_lim = None
            need_main_bots = not use_parallel
            r_sha = _file_sha256(r_pt) if (g_name == "tic_tac_toe" and r_pt.is_file()) else None
            n_sha = _file_sha256(n_pt) if (g_name == "tic_tac_toe" and n_pt.is_file()) else None

            if g_name == "tic_tac_toe":
                if (r_sha is not None and ("az", r_sha) not in oracle_sha_cache) or (
                    n_sha is not None and ("pvs", n_sha) not in oracle_sha_cache
                ):
                    need_main_bots = True

            if need_main_bots:
                az_bot, az_lim, pvs_bot, pvs_lim = _build_sota_bots(game, md)

            if r_pt.is_file():
                az_indices[md.name] = len(pool)
                pool.append((
                    f"Gumbel+ResNet @ {md.name}",
                    None if use_parallel else az_bot,
                    None if use_parallel else az_lim,
                    "az",
                    md.name,
                    {"kind": "az", "milestone_dir": str(md.resolve())},
                ))
                if g_name == "tic_tac_toe" and r_sha is not None:
                    if ("az", r_sha) not in oracle_sha_cache:
                        ver = verify_policy_against_all_replies(az_bot, az_lim, seed=42, game=game)
                        oracle_sha_cache[("az", r_sha)] = int(ver["total_terminal_losses"])
                    oracle_losses[(md.name, "az")] = oracle_sha_cache[("az", r_sha)]

            if n_pt.is_file():
                pvs_indices[md.name] = len(pool)
                pool.append((
                    f"C++17 PVS+NNUE @ {md.name}",
                    None if use_parallel else pvs_bot,
                    None if use_parallel else pvs_lim,
                    "pvs",
                    md.name,
                    {"kind": "pvs", "milestone_dir": str(md.resolve())},
                ))
                if g_name == "tic_tac_toe" and n_sha is not None:
                    if ("pvs", n_sha) not in oracle_sha_cache:
                        ver = verify_policy_against_all_replies(pvs_bot, pvs_lim, seed=42, game=game)
                        oracle_sha_cache[("pvs", n_sha)] = int(ver["total_terminal_losses"])
                    oracle_losses[(md.name, "pvs")] = oracle_sha_cache[("pvs", n_sha)]

        if use_parallel and g_name == "tic_tac_toe":
            # Free any cached TTT models in the parent process before spawning workers
            clear_resnet_cache()
            clear_nnue_cache()

        n = len(pool)
        score_matrix: dict[tuple[int, int], float] = {}
        games_matrix: dict[tuple[int, int], int] = {}
        ms_accum = {i: [] for i in range(n)}

        # Determine pairings:
        # 1. Anchor vs Anchor (keeps anchor ladder connected)
        # 2. Every milestone bot vs all 3 anchors
        # 3. Every pair within az family, every pair within pvs family
        # 4. Cross-family at same milestone (az@m vs pvs@m)
        pairings: set[tuple[int, int]] = set()
        for a in range(3):
            for b in range(a + 1, 3):
                pairings.add((a, b))
        for idx in range(3, n):
            for a in range(3):
                pairings.add((a, idx))
        az_list = list(az_indices.values())
        for i_pos in range(len(az_list)):
            for j_pos in range(i_pos + 1, len(az_list)):
                pairings.add((az_list[i_pos], az_list[j_pos]))
        pvs_list = list(pvs_indices.values())
        for i_pos in range(len(pvs_list)):
            for j_pos in range(i_pos + 1, len(pvs_list)):
                pairings.add((pvs_list[i_pos], pvs_list[j_pos]))
        for md in valid_dirs:
            if md.name in az_indices and md.name in pvs_indices:
                pairings.add((min(az_indices[md.name], pvs_indices[md.name]), max(az_indices[md.name], pvs_indices[md.name])))

        sorted_pairings = sorted(pairings)
        total_pairings = len(sorted_pairings)
        t_game_start = time.perf_counter()
        print(
            f"\n=== Cross-Milestone Tournament [{g_name}]: {n} participants, {total_pairings} pairings (jobs={jobs}) ===",
            flush=True,
        )

        if use_parallel:
            tasks = [
                {
                    "game_name": g_name,
                    "i": i,
                    "j": j,
                    "spec_i": pool[i][5],
                    "spec_j": pool[j][5],
                    "games": games_per_pair,
                    "seed": seed + g_idx * 1000 + p_idx * 23,
                    "opening_offset": p_idx - 1,
                }
                for p_idx, (i, j) in enumerate(sorted_pairings, 1)
            ]
            done = 0
            with ProcessPoolExecutor(max_workers=jobs) as executor:
                futures = [executor.submit(_eval_cross_pair_worker, t) for t in tasks]
                for fut in as_completed(futures):
                    i, j, pts_i, ng, ms_i = fut.result()
                    pts_j = ng - pts_i
                    score_matrix[(i, j)] = pts_i
                    score_matrix[(j, i)] = pts_j
                    games_matrix[(i, j)] = ng
                    games_matrix[(j, i)] = ng
                    ms_accum[i].append(ms_i)
                    done += 1
                    if done % 10 == 0 or done == total_pairings:
                        elapsed = time.perf_counter() - t_game_start
                        print(
                            f"  [{g_name}] {done}/{total_pairings} pairings done ({elapsed:.1f}s)",
                            flush=True,
                        )
        else:
            for p_idx, (i, j) in enumerate(sorted_pairings, 1):
                pts_i, ng, ms_i = play_balanced_series(
                    game,
                    pool[i][1],
                    pool[i][2],
                    pool[j][1],
                    pool[j][2],
                    games=games_per_pair,
                    seed=seed + g_idx * 1000 + p_idx * 23,
                    opening_offset=p_idx - 1,
                )
                pts_j = ng - pts_i
                score_matrix[(i, j)] = pts_i
                score_matrix[(j, i)] = pts_j
                games_matrix[(i, j)] = ng
                games_matrix[(j, i)] = ng
                ms_accum[i].append(ms_i)
                if p_idx % 10 == 0 or p_idx == total_pairings:
                    elapsed = time.perf_counter() - t_game_start
                    print(
                        f"  [{g_name}] {p_idx}/{total_pairings} pairings done ({elapsed:.1f}s)",
                        flush=True,
                    )

        elos = fit_bradley_terry_elo(n, score_matrix, games_matrix, anchor_idx=0, anchor_elo=1000.0)

        # Build ranking table for cross_milestone_elo.md
        standings = []
        for idx in range(n):
            tot_pts = sum(score_matrix.get((idx, j), 0.0) for j in range(n) if j != idx)
            tot_g = sum(games_matrix.get((idx, j), 0) for j in range(n) if j != idx)
            standings.append((elos[idx], tot_pts, tot_g, pool[idx][0]))
        standings.sort(key=lambda x: (x[0], x[1]), reverse=True)

        cross_md.extend([
            f"## {g_name.upper()} — Joint Bradley-Terry Standings",
            "",
            "| Rank | Participant | Bradley-Terry Elo | Points / Games | Score % |",
            "| :---: | :--- | :---: | :---: | :---: |",
        ])
        for rk, (elo_v, pts_v, g_v, label) in enumerate(standings, 1):
            pct = 100.0 * pts_v / max(1, g_v)
            cross_md.append(f"| #{rk} | {label} | **{elo_v:.1f}** | {pts_v:.1f} / {g_v} | {pct:.1f}% |")
        cross_md.append("")

        # Also update per-milestone summary rows for CSV / milestones_table.md
        for md in valid_dirs:
            meta_p = md / "milestone_meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
            g_meta = meta.get("games", {}).get(g_name, {})
            tag = meta.get("tag", md.name)
            t_hrs = float(meta.get("target_hours", parse_milestone_hours(tag)))
            g_sec = float(g_meta.get("game_train_seconds", 0.0))
            a_hrs = (g_sec / 3600.0) if g_meta else t_hrs

            az_i = az_indices.get(md.name)
            pvs_i = pvs_indices.get(md.name)
            az_uct_pts = (score_matrix.get((az_i, 0), 0.0) + score_matrix.get((az_i, 1), 0.0)) if az_i is not None else 0.0
            az_uct_g = (games_matrix.get((az_i, 0), 0) + games_matrix.get((az_i, 1), 0)) if az_i is not None else 0
            pvs_ab_pts = score_matrix.get((pvs_i, 2), 0.0) if pvs_i is not None else 0.0
            pvs_ab_g = games_matrix.get((pvs_i, 2), 0) if pvs_i is not None else 0

            summary_rows.append({
                "milestone": tag,
                "target_hours": round(t_hrs, 6),
                "actual_train_hours": round(a_hrs, 4),
                "game": g_name,
                "generation": int(g_meta.get("generation", 0)),
                "game_train_min": round(g_sec / 60.0, 2),
                "total_positions": int(g_meta.get("total_positions", 0)),
                "resnet_v_loss": round(float(g_meta.get("resnet_v_loss", 0.0)), 4),
                "resnet_p_loss": round(float(g_meta.get("resnet_p_loss", 0.0)), 4),
                "nnue_loss": round(float(g_meta.get("nnue_loss", 0.0)), 4),
                "az_vs_uct_pct": round(100.0 * az_uct_pts / max(1, az_uct_g), 1),
                "az_elo": elos[az_i] if az_i is not None else 0.0,
                "az_ms_per_move": round(sum(ms_accum[az_i]) / max(1, len(ms_accum[az_i])), 1) if az_i is not None else 0.0,
                "pvs_vs_ab_pct": round(100.0 * pvs_ab_pts / max(1, pvs_ab_g), 1),
                "pvs_elo": elos[pvs_i] if pvs_i is not None else 0.0,
                "pvs_ms_per_move": round(sum(ms_accum[pvs_i]) / max(1, len(ms_accum[pvs_i])), 1) if pvs_i is not None else 0.0,
                "ttt_az_losses": oracle_losses.get((md.name, "az"), ""),
                "ttt_pvs_losses": oracle_losses.get((md.name, "pvs"), ""),
            })

    clear_resnet_cache()
    clear_nnue_cache()

    write_milestone_reports(summary_rows, out_dir)
    cross_path = out_dir / "cross_milestone_elo.md"
    _atomic_write_text(cross_path, "\n".join(cross_md))
    return cross_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate frozen RL milestones and export Elo tables")
    parser.add_argument("--milestones-dir", default="runs/league_rl/milestones", help="Directory containing milestone folders (0h, 0.5h, ...)")
    parser.add_argument("--output-dir", default="runs/league_rl", help="Directory where CSV & Markdown Elo reports will be saved")
    parser.add_argument("--games", choices=["all", "tic_tac_toe", "gomoku", "xiangqi"], default="all")
    parser.add_argument("--games-per-pair", type=int, default=4, help="Side-balanced games per matchup")
    parser.add_argument("--cross-milestone", action="store_true", help="Run full cross-milestone Bradley-Terry Round-Robin tournament")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel worker processes for cross-milestone tournament")
    parser.add_argument("--seed", type=int, default=12000)
    args = parser.parse_args(argv)

    games = ["tic_tac_toe", "gomoku", "xiangqi"] if args.games == "all" else [args.games]
    m_dir = Path(args.milestones_dir)
    out_dir = Path(args.output_dir)

    if args.cross_milestone:
        cross_path = run_cross_milestone_tournament(
            milestones_dir=m_dir,
            games=games,
            games_per_pair=args.games_per_pair,
            out_dir=out_dir,
            seed=args.seed,
            jobs=args.jobs,
        )
        print(f"Exported cross-milestone tournament standings -> {cross_path}")
        print(f"Updated summary tables -> {out_dir / 'milestones_summary.csv'} & {out_dir / 'milestones_table.md'}")
        return 0

    m_dirs = discover_milestone_dirs(m_dir)
    if not m_dirs:
        print(f"No milestone directories found in {m_dir}", file=sys.stderr)
        return 1

    all_rows = []
    prev_rows = None
    prev_dir = None
    for idx, md in enumerate(m_dirs):
        print(f"[Evaluating milestone {md.name}] ...", flush=True)
        res = evaluate_single_milestone_gauntlet(
            milestone_dir=md,
            games=games,
            games_per_anchor=args.games_per_pair,
            prev_rows_by_game=prev_rows,
            prev_milestone_dir=prev_dir,
            seed=args.seed + idx * 500,
        )
        all_rows.extend(res["rows"])
        prev_rows = res["rows_by_game"]
        prev_dir = md

    csv_p, md_p = write_milestone_reports(all_rows, out_dir)
    print(f"Exported milestone summary -> {csv_p}")
    print(f"Exported Markdown table    -> {md_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
