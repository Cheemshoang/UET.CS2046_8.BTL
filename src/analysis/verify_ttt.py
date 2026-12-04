"""Exhaustive adversary-reply verification on 3x3 Tic-Tac-Toe."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import time
import uuid

from src.games.connect_n import ConnectN
from src.strategies.mcts import MCTSAgent
from src.strategies.minimax import MinimaxAgent


def verify_policy_against_all_replies(bot, budget: dict, seed: int = 42, game=None) -> dict:
    """Verify whether `bot` never loses against any legal opponent reply on 3x3 Tic-Tac-Toe.

    At each distinct reachable board state where it is the bot's turn, `bot.select_move`
    is invoked once with `random.Random(seed)` so the evaluation defines a fixed,
    reproducible state-dependent policy.
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if game is None:
        game = ConnectN("tic_tac_toe", 3, 3)
    if getattr(game, "size", None) != 3 or getattr(game, "connect", None) != 3:
        raise ValueError("Exhaustive reply verification requires 3x3 Tic-Tac-Toe")

    started = time.perf_counter()
    by_side = {}
    overall_counterexample = None

    for bot_side, side_label in ((1, "X"), (-1, "O")):
        memo = {}
        visited_states = set()
        bot_states = set()
        terminal_wins = set()
        terminal_draws = set()
        terminal_losses = set()

        def solve(state):
            out = game.outcome(state)
            if out is not None:
                if out == bot_side:
                    terminal_wins.add(state.board)
                elif out == 0:
                    terminal_draws.add(state.board)
                else:
                    terminal_losses.add(state.board)
                return (out == -bot_side, [])

            key = (state.board, state.to_move)
            if key in memo:
                return memo[key]

            visited_states.add(key)
            legal = game.legal_moves(state)
            if state.to_move == bot_side:
                bot_states.add(key)
                before_board = state.board
                decision = bot.select_move(state, list(legal), budget, random.Random(seed))
                if state.board != before_board:
                    raise RuntimeError("Strategy mutated input state during verification")
                if decision.move not in legal:
                    raise RuntimeError(f"Strategy returned illegal move {decision.move}")
                can_lose, suffix = solve(game.apply_move(state, decision.move))
                res = (can_lose, [list(decision.move)] + suffix if can_lose else [])
            else:
                found_loss = False
                loss_line = []
                for mv in legal:
                    child_lose, suffix = solve(game.apply_move(state, mv))
                    if child_lose and not found_loss:
                        found_loss = True
                        loss_line = [list(mv)] + suffix
                res = (found_loss, loss_line)

            memo[key] = res
            return res

        can_lose, losing_line = solve(game.initial_state())
        if can_lose and overall_counterexample is None:
            overall_counterexample = {"bot_side": side_label, "moves": losing_line}

        by_side[side_label] = {
            "bot_side": bot_side,
            "never_loses": not can_lose,
            "reachable_states": len(visited_states),
            "bot_decisions": len(bot_states),
            "terminal_wins": len(terminal_wins),
            "terminal_draws": len(terminal_draws),
            "terminal_losses": len(terminal_losses),
            "counterexample": losing_line if can_lose else None,
        }

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    total_losses = by_side["X"]["terminal_losses"] + by_side["O"]["terminal_losses"]
    return {
        "seed": seed,
        "never_loses": total_losses == 0,
        "elapsed_ms": elapsed_ms,
        "total_reachable_states": by_side["X"]["reachable_states"] + by_side["O"]["reachable_states"],
        "total_bot_decisions": by_side["X"]["bot_decisions"] + by_side["O"]["bot_decisions"],
        "total_terminal_wins": by_side["X"]["terminal_wins"] + by_side["O"]["terminal_wins"],
        "total_terminal_draws": by_side["X"]["terminal_draws"] + by_side["O"]["terminal_draws"],
        "total_terminal_losses": total_losses,
        "counterexample": overall_counterexample,
        "sides": by_side,
    }


DEFAULT_VERIFICATION_SUITE = [
    {"label": "Minimax + Alpha-Beta (d=9)", "strategy": "minimax", "params": {"alpha_beta": True}, "budget": {"depth": 9}},
    {"label": "MCTS UCT Random (c=sqrt2, iter=100)", "strategy": "mcts", "params": {"rollout_policy": "random"}, "budget": {"iterations": 100}},
    {"label": "MCTS UCT Random (c=sqrt2, iter=300)", "strategy": "mcts", "params": {"rollout_policy": "random"}, "budget": {"iterations": 300}},
    {"label": "MCTS UCT Random (c=sqrt2, iter=1000)", "strategy": "mcts", "params": {"rollout_policy": "random"}, "budget": {"iterations": 1000}},
    {"label": "MCTS UCT Random (c=1.4, iter=1000)", "strategy": "mcts", "params": {"c": 1.4, "rollout_policy": "random"}, "budget": {"iterations": 1000}},
    {"label": "MCTS UCT Random (c=1.4, iter=3000)", "strategy": "mcts", "params": {"c": 1.4, "rollout_policy": "random"}, "budget": {"iterations": 3000}},
    {"label": "MCTS UCT Heuristic (c=1.4, iter=100)", "strategy": "mcts", "params": {"c": 1.4, "rollout_policy": "heuristic"}, "budget": {"iterations": 100}},
    {"label": "MCTS UCT Heuristic (c=1.4, iter=300)", "strategy": "mcts", "params": {"c": 1.4, "rollout_policy": "heuristic"}, "budget": {"iterations": 300}},
]


def _format_verification_latex(rows: list[dict]) -> str:
    lines = [
        "% Exhaustive 3x3 Tic-Tac-Toe non-loss verification across all legal opponent replies",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Exhaustive 3\\times 3 Non-Loss Verification Against All Legal Opponent Replies}",
        "\\begin{tabular}{lrrrrl}",
        "\\hline",
        "Policy & Bot States & Term. Wins & Term. Draws & Term. Losses & Verified Non-Loss \\\\",
        "\\hline",
    ]
    for r in rows:
        label = r["label"].replace("_", "\\_")
        status = "Yes" if r["never_loses"] else "No"
        lines.append(
            f"{label} & {r['bot_decisions']} & {r['terminal_wins']} & "
            f"{r['terminal_draws']} & {r['terminal_losses']} & {status} \\\\"
        )
    lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    return "\n".join(lines)


def run_ttt_verification(suite=None, seed: int = 42, output: str = "runs") -> Path:
    game = ConnectN("tic_tac_toe", 3, 3)
    if suite is None:
        suite = DEFAULT_VERIFICATION_SUITE

    csv_rows = []
    full_records = []

    for spec in suite:
        strat = spec["strategy"]
        params = spec.get("params", {})
        budget = spec.get("budget", {})
        if strat == "minimax":
            bot = MinimaxAgent(game, **params)
        elif strat == "mcts":
            bot = MCTSAgent(game, **params)
        else:
            raise ValueError(f"Unsupported verification strategy: {strat}")

        result = verify_policy_against_all_replies(bot, budget=budget, seed=seed, game=game)
        record = {
            "label": spec["label"],
            "strategy": strat,
            "params": params,
            "budget": budget,
            **result,
        }
        full_records.append(record)
        csv_rows.append({
            "label": spec["label"],
            "strategy": strat,
            "seed": seed,
            "never_loses": result["never_loses"],
            "reachable_states": result["total_reachable_states"],
            "bot_decisions": result["total_bot_decisions"],
            "terminal_wins": result["total_terminal_wins"],
            "terminal_draws": result["total_terminal_draws"],
            "terminal_losses": result["total_terminal_losses"],
            "elapsed_ms": result["elapsed_ms"],
            "counterexample": json.dumps(result["counterexample"]) if result["counterexample"] else "",
        })

    created = datetime.now(timezone.utc)
    directory = Path(output).resolve() / f"verify-ttt-{created:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)

    metadata = {
        "schema_version": 1,
        "created_at": created.isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": seed,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (directory / "verification.json").write_text(json.dumps(full_records, indent=2), encoding="utf-8")

    csv_path = directory / "verification.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    (directory / "ieee_ttt_verification.tex").write_text(_format_verification_latex(csv_rows), encoding="utf-8")
    return csv_path
