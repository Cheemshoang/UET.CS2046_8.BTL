"""Compare pure Minimax and Alpha-Beta pruning on identical board states."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import statistics
import time
import uuid

from src.games.registry import create_game
from src.strategies.minimax import MinimaxAgent

DEFAULT_CASES = [
    {
        "label": "ttt_empty_opening",
        "game": {"name": "tic_tac_toe", "size": 3, "connect": 3},
        "moves": [],
        "depths": [9],
    },
    {
        "label": "ttt_midgame_ply2",
        "game": {"name": "tic_tac_toe", "size": 3, "connect": 3},
        "moves": [[1, 1], [0, 0]],
        "depths": [7],
    },
    {
        "label": "ttt_tactical_ply4",
        "game": {"name": "tic_tac_toe", "size": 3, "connect": 3},
        "moves": [[1, 1], [0, 0], [0, 2], [2, 0]],
        "depths": [5],
    },
    {
        "label": "gomoku_opening_ply4",
        "game": {"name": "gomoku", "size": 15, "connect": 5},
        "moves": [[7, 7], [7, 8], [8, 7], [6, 8]],
        "depths": [3, 4],
        "max_candidates": 8,
    },
    {
        "label": "gomoku_tactical_ply8",
        "game": {"name": "gomoku", "size": 15, "connect": 5},
        "moves": [[7, 7], [7, 8], [8, 7], [6, 8], [8, 8], [6, 6], [6, 7], [5, 7]],
        "depths": [3, 4],
        "max_candidates": 8,
    },
    {
        "label": "xiangqi_central_opening_ply4",
        "game": {"name": "xiangqi"},
        "moves": [[9, 1, 7, 2], [2, 1, 2, 4], [9, 7, 7, 6], [0, 7, 2, 6]],
        "depths": [3],
        "max_candidates": 12,
    },
]


def _normalize_move(move):
    if isinstance(move, list):
        return tuple(move)
    return move


def evaluate_minimax_cases(cases=None, seed=42, repeats=3):
    if cases is None:
        cases = DEFAULT_CASES
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty list")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    prepared = []
    for idx, case in enumerate(cases):
        if not isinstance(case, dict) or "game" not in case:
            raise ValueError("Each case must be an object with a 'game' spec")
        game = create_game(case["game"])
        state = game.initial_state()
        for raw_mv in case.get("moves", []):
            state = game.apply_move(state, _normalize_move(raw_mv))
        if game.outcome(state) is not None:
            raise ValueError(f"Case {idx} position must be nonterminal")
        depths = case.get("depths")
        if (
            not isinstance(depths, list)
            or not depths
            or any(type(d) is not int or not 1 <= d <= 225 for d in depths)
        ):
            raise ValueError("depths must be a nonempty list of integers in [1, 225]")
        max_candidates = case.get("max_candidates", 8)
        move_ordering = case.get("move_ordering", True)
        radius = case.get("radius", 1)
        MinimaxAgent(game, max_candidates=max_candidates, move_ordering=move_ordering, radius=radius)
        label = case.get("label", f"{game.name}_case_{idx}")
        prepared.append((idx, label, case, game, state))

    rows = []
    paired_summary = []

    for idx, label, case, game, state in prepared:
        max_candidates = case.get("max_candidates", 8)
        move_ordering = case.get("move_ordering", True)
        radius = case.get("radius", 1)
        legal = game.legal_moves(state)

        for depth in case["depths"]:
            per_mode = {}
            for enabled in (False, True):
                bot = MinimaxAgent(
                    game,
                    max_candidates=max_candidates,
                    alpha_beta=enabled,
                    move_ordering=move_ordering,
                    iterative_deepening=False,
                    use_tt=False,
                    radius=radius,
                )
                timings = []
                decision = None
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    decision = bot.select_move(state, legal, {"depth": depth, "timeout_seconds": 120}, random.Random(seed))
                    timings.append((time.perf_counter() - t0) * 1000.0)
                median_ms = round(statistics.median(timings), 3)
                scores = {tuple(c["move"]): c["score"] for c in decision.metrics["candidates"]}
                entry = {
                    "case": idx,
                    "label": label,
                    "game": game.name,
                    "ply": len(case.get("moves", [])),
                    "to_move": state.to_move,
                    "depth": depth,
                    "move_ordering": move_ordering,
                    "alpha_beta": enabled,
                    "best_score": max(scores.values()),
                    "move": json.dumps(list(decision.move)),
                    "nodes": decision.metrics["nodes"],
                    "cutoffs": decision.metrics["cutoffs"],
                    "think_ms": median_ms,
                }
                rows.append(entry)
                per_mode[enabled] = (entry, scores, decision.move)

            pure_entry, pure_scores, pure_move = per_mode[False]
            ab_entry, ab_scores, ab_move = per_mode[True]
            if pure_scores != ab_scores or pure_move != ab_move:
                raise RuntimeError(
                    f"Minimax and Alpha-Beta disagreed on {label} (depth={depth}): "
                    f"move {pure_move} vs {ab_move}"
                )

            pure_nodes = pure_entry["nodes"]
            ab_nodes = ab_entry["nodes"]
            reduction_pct = round(100.0 * (1.0 - ab_nodes / max(1, pure_nodes)), 2)
            speedup = round(pure_entry["think_ms"] / max(0.001, ab_entry["think_ms"]), 2)
            paired_summary.append({
                "case": idx,
                "label": label,
                "game": game.name,
                "ply": len(case.get("moves", [])),
                "depth": depth,
                "best_score": pure_entry["best_score"],
                "move": pure_entry["move"],
                "minimax_nodes": pure_nodes,
                "alphabeta_nodes": ab_nodes,
                "alphabeta_cutoffs": ab_entry["cutoffs"],
                "node_reduction_pct": reduction_pct,
                "minimax_ms": pure_entry["think_ms"],
                "alphabeta_ms": ab_entry["think_ms"],
                "speedup": speedup,
            })

    return rows, paired_summary


def _format_latex_table(paired_summary: list[dict]) -> str:
    lines = [
        "% Matched-position Minimax vs. Alpha-Beta comparison",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Search Cost on Identical Positions: Pure Minimax vs. Alpha-Beta}",
        "\\begin{tabular}{llrrrrrr}",
        "\\hline",
        "Position & $d$ & MM Nodes & AB Nodes & Cutoffs & Saved\\% & MM (ms) & AB (ms) \\\\",
        "\\hline",
    ]
    for item in paired_summary:
        label = item["label"].replace("_", "\\_")
        lines.append(
            f"{label} & {item['depth']} & {item['minimax_nodes']} & {item['alphabeta_nodes']} & "
            f"{item['alphabeta_cutoffs']} & {item['node_reduction_pct']:.1f}\\% & "
            f"{item['minimax_ms']:.2f} & {item['alphabeta_ms']:.2f} \\\\"
        )
    lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    return "\n".join(lines)


def run_minimax_comparison(config_path=None, output="runs", repeats=3):
    if config_path is not None:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("Comparison config must be a JSON object")
        cases = raw.get("cases")
        seed = raw.get("seed", 42)
        repeats = raw.get("repeats", repeats)
    else:
        cases = DEFAULT_CASES
        seed = 42
        raw = {"seed": seed, "repeats": repeats, "cases": cases}

    rows, paired_summary = evaluate_minimax_cases(cases=cases, seed=seed, repeats=repeats)

    created = datetime.now(timezone.utc)
    directory = Path(output).resolve() / f"minimax-{created:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)

    metadata = {
        "schema_version": 1,
        "created_at": created.isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": seed,
        "repeats": repeats,
    }
    (directory / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (directory / "summary.json").write_text(json.dumps(paired_summary, indent=2), encoding="utf-8")

    csv_path = directory / "comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    paired_csv = directory / "paired_summary.csv"
    with paired_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_summary[0].keys()))
        writer.writeheader()
        writer.writerows(paired_summary)

    (directory / "ieee_minimax_table.tex").write_text(_format_latex_table(paired_summary), encoding="utf-8")
    return paired_csv
