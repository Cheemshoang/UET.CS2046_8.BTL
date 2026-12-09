"""Verify and summarize one preliminary 50-game Tic-tac-toe run for the paper."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
from pathlib import Path

from scripts.plot_ieee import load_run_data
from src.games.connect_n import ConnectN


def wilson_interval(successes, total):
    if not 0 <= successes <= total or total < 1:
        raise ValueError("Wilson counts must satisfy 0 <= successes <= total, total > 0")
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--wall-seconds", type=float, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.wall_seconds) or args.wall_seconds <= 0:
        raise ValueError("Wall time must be positive and finite")
    run_dir = args.run_dir.resolve()
    _, matches = load_run_data(run_dir)
    configs = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if len(configs) != 1 or configs[0]["games"] != 50 or not configs[0]["swap_sides"]:
        raise ValueError("Expected one balanced 50-game configuration")
    expected_mcts = configs[0]["players"][1]
    if (expected_mcts["params"]["c"] != 1.4
            or expected_mcts["params"]["rollout_policy"] != "random"
            or expected_mcts["params"]["uct_variant"] != "standard"
            or expected_mcts["budget"]["iterations"] != 1000):
        raise ValueError("This report documents standard/random MCTS at c=1.4 and 1000 iterations")
    if len(matches) != 50:
        raise ValueError("This preliminary report requires exactly 50 games")

    # Small endpoint and symmetry checks for the interval calculation.
    assert abs(wilson_interval(0, 50)[0]) < 1e-12
    assert abs(wilson_interval(50, 50)[1] - 1) < 1e-12
    assert math.isclose(wilson_interval(1, 50)[0], 1 - wilson_interval(49, 50)[1])

    game = ConnectN()
    rows, root_example = [], None
    times = {"mcts": [], "alpha_beta": []}
    for match in matches:
        expected_players = [configs[0]["players"][i] for i in match["player_order"]]
        if match["players"] != expected_players:
            raise ValueError("Match player settings differ from the saved configuration")
        if match["game"] != {"name": "tic_tac_toe", "size": 3, "connect": 3}:
            raise ValueError("Expected the standard 3x3 game")
        if match["reason"] != "normal":
            raise ValueError("Investigate technical losses before reporting gameplay strength")
        mcts_indices = [i for i, p in enumerate(match["players"])
                        if p["strategy"].endswith(":MCTSAgent")]
        if len(mcts_indices) != 1:
            raise ValueError("Expected one MCTS player per match")
        mcts_side = 1 if mcts_indices[0] == 0 else -1
        state = game.initial_state()
        for ply, turn in enumerate(match["moves"]):
            if turn["player"] != state.to_move:
                raise ValueError("Replay side does not match the engine")
            is_mcts = turn["player"] == mcts_side
            times["mcts" if is_mcts else "alpha_beta"].append(turn["think_ms"])
            if is_mcts:
                metrics = turn["metrics"]
                assert metrics["iterations"] == 1000
                assert sum(c["visits"] for c in metrics["candidates"]) == 1000
                if root_example is None:
                    root_example = {
                        "seed": match["seed"], "ply": ply, "side": mcts_side,
                        "board": list(state.board), "chosen_move": turn["move"],
                        "metrics": metrics,
                    }
            state = game.apply_move(state, turn["move"])
        if game.outcome(state) != match["result"] or list(state.board) != match["final_board"]:
            raise ValueError("Replayed terminal state disagrees with the saved result")
        result = "draw" if match["result"] == 0 else (
            "win" if match["result"] == mcts_side else "loss")
        rows.append({"seed": match["seed"], "mcts_side": mcts_side,
                     "mcts_result": result, "reason": match["reason"],
                     "moves": len(match["moves"])})

    groups = {}
    for label, side in (("first", 1), ("second", -1), ("overall", None)):
        selected = [r for r in rows if side is None or r["mcts_side"] == side]
        counts = {key: sum(r["mcts_result"] == key for r in selected)
                  for key in ("win", "draw", "loss")}
        groups[label] = {"games": len(selected), **counts,
                         "score_rate": (counts["win"] + 0.5 * counts["draw"]) / len(selected)}
    assert groups["first"]["games"] == groups["second"]["games"] == 25
    assert sum(groups["overall"][key] for key in ("win", "draw", "loss")) == 50
    assert len({r["seed"] for r in rows}) == 50

    project = Path(__file__).resolve().parents[1]
    data = project / "paper" / "data"
    figures = project / "paper" / "figures"
    data.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment": "preliminary_fixed_configuration_not_tuned",
        "run_id": run_dir.name,
        "source_run": run_dir.relative_to(project).as_posix(),
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project, text=True).strip(),
        "config": configs,
        "metadata": json.loads((run_dir / "metadata.json").read_text(encoding="utf-8")),
        "hardware": {"cpu_description": platform.processor(), "logical_cpus": os.cpu_count()},
        "raw_log_sha256": hashlib.sha256((run_dir / "games.jsonl").read_bytes()).hexdigest(),
        "cli_wall_seconds": args.wall_seconds,
        "technical_losses": 0,
        "outcomes_from_mcts_perspective": groups,
        "mcts_loss_rate_wilson_95": wilson_interval(groups["overall"]["loss"], 50),
        "thinking_time_ms": {
            agent: {"moves": len(values), "mean": statistics.mean(values),
                    "median": statistics.median(values)}
            for agent, values in times.items()
        },
        "mean_game_length": statistics.mean(r["moves"] for r in rows),
        "losing_seeds": [r["seed"] for r in rows if r["mcts_result"] == "loss"],
        "root_example": root_example,
    }
    (data / "ttt50_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (data / "ttt50_matches.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    shutil.copy2(run_dir / "games.jsonl", data / "ttt50_games.jsonl")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    counts = groups["overall"]
    values = [counts[k] for k in ("win", "draw", "loss")]
    fig, ax = plt.subplots(figsize=(3.5, 2.25), layout="constrained")
    bars = ax.bar(["Win", "Draw", "Loss"], values,
                  color=["#009E73", "#0072B2", "#D55E00"], width=0.55)
    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Number of games")
    ax.set_ylim(0, 55)
    ax.set_yticks(range(0, 51, 10))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for suffix in ("pdf", "png"):
        fig.savefig(figures / f"ttt50_outcomes.{suffix}", dpi=300)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("config", "metadata", "root_example")}, indent=2))
    print("ROOT EXAMPLE", json.dumps(root_example, indent=2))


if __name__ == "__main__":
    main()
