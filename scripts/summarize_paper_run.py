"""Replay, aggregate, and archive an experiment without pooling different settings."""

import argparse
import csv
import gzip
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

from src.games.registry import create_game


def summarize(config, matches):
    if len(matches) != config["games"]:
        raise ValueError("Incomplete configuration: do not report a partial cohort")
    if len({m["seed"] for m in matches}) != len(matches):
        raise ValueError("Duplicate match seeds")
    expected_seeds = set(range(config["seed"], config["seed"] + config["games"]))
    if {m["seed"] for m in matches} != expected_seeds:
        raise ValueError("Unexpected seed range")
    game = create_game(config["game"])
    players = []
    for index, player in enumerate(config["players"]):
        stats = {"player": player, "wins": 0, "draws": 0, "losses": 0,
                 "first_games": 0, "second_games": 0, "technical_losses": 0,
                 "mcts_decisions": 0, "root_revisit_decisions": 0,
                 "by_side": {side: {k: 0 for k in ("wins", "draws", "losses")}
                             for side in ("first", "second")}}
        thinking, nodes, cutoffs = [], [], []
        for match in matches:
            if match["game"] != config["game"]:
                raise ValueError("Mixed game definitions")
            order = match["player_order"]
            expected_order = [1, 0] if config["swap_sides"] and (match["seed"] - config["seed"]) % 2 else [0, 1]
            if order != expected_order or match["players"] != [config["players"][i] for i in order]:
                raise ValueError("Wrong side schedule or player settings")
            side = 1 if order[0] == index else -1
            stats["first_games" if side == 1 else "second_games"] += 1
            if match["reason"] != "normal":
                stats["technical_losses"] += match["result"] == -side
                continue
            outcome = "draws" if match["result"] == 0 else (
                "wins" if match["result"] == side else "losses")
            stats[outcome] += 1
            stats["by_side"]["first" if side == 1 else "second"][outcome] += 1
            for turn in match["moves"]:
                if turn["player"] == side:
                    if "iterations" in turn["metrics"]:
                        stats["mcts_decisions"] += 1
                        stats["root_revisit_decisions"] += any(
                            c["visits"] > 1 for c in turn["metrics"]["candidates"])
                    thinking.append(turn["think_ms"])
                    nodes.append(turn["metrics"].get("nodes", 0))
                    cutoffs.append(turn["metrics"].get("cutoffs", 0))
        normal = stats["wins"] + stats["draws"] + stats["losses"]
        stats.update(normal_games=normal,
                     win_rate=stats["wins"] / normal if normal else None,
                     loss_rate=stats["losses"] / normal if normal else None,
                     score_rate=(stats["wins"] + 0.5 * stats["draws"]) / normal if normal else None,
                     moves=len(thinking),
                     mean_think_ms=statistics.mean(thinking) if thinking else None,
                     median_think_ms=statistics.median(thinking) if thinking else None,
                     mean_nodes=statistics.mean(nodes) if nodes else None,
                     mean_cutoffs=statistics.mean(cutoffs) if cutoffs else None)
        players.append(stats)
    for match in matches:
        state = game.initial_state()
        for turn in match["moves"]:
            if turn["player"] != state.to_move:
                raise ValueError("Invalid replay turn")
            state = game.apply_move(state, turn["move"])
            if "iterations" in turn["metrics"]:
                metrics = turn["metrics"]
                if sum(c["visits"] for c in metrics["candidates"]) != metrics["iterations"]:
                    raise ValueError("MCTS visit conservation failed")
        if list(state.board) != match["final_board"]:
            raise ValueError("Replay final board differs from log")
        if match["reason"] == "normal" and game.outcome(state) != match["result"]:
            raise ValueError("Replay terminal outcome differs from log")
    return {"config": config, "games": len(matches),
            "technical_games": sum(m["reason"] != "normal" for m in matches),
            "mean_game_length": statistics.mean(len(m["moves"]) for m in matches),
            "players": players}


def select_params(cohorts):
    eligible = [c for c in cohorts if c["technical_games"] == 0
                and c["players"][1]["normal_games"] >= 50]
    if not eligible:
        raise ValueError("No complete error-free tuning cohort")
    return min(eligible, key=lambda c: (
        -c["players"][1]["score_rate"],
        c["config"]["players"][1]["budget"]["iterations"],
        abs(c["config"]["players"][1]["params"]["c"] - 1.4),
        c["config"]["players"][1]["params"]["c"]))


def key(game, players):
    return json.dumps([game, players], sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("name", help="Dataset name, e.g. e2_ttt")
    parser.add_argument("--wall-seconds", type=float)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Dataset name must be alphanumeric with optional underscores")
    project = Path(__file__).resolve().parents[1]
    run = args.run_dir.resolve()
    configs = json.loads((run / "config.json").read_text(encoding="utf-8"))
    grouped = {key(c["game"], c["players"]): [] for c in configs}
    with (run / "games.jsonl").open(encoding="utf-8") as log:
        for line in log:
            match = json.loads(line)
            order = match["player_order"]
            canonical = [match["players"][order.index(i)] for i in range(2)]
            cohort_key = key(match["game"], canonical)
            if cohort_key not in grouped:
                raise ValueError("Logged cohort is missing from run config")
            grouped[cohort_key].append(match)
    if len(grouped) != len(configs):
        raise ValueError("Duplicate configurations must have separate run IDs")
    cohorts = [summarize(c, grouped[key(c["game"], c["players"])]) for c in configs]
    destination = project / "paper" / "data" / "experiments" / args.name
    destination.mkdir(parents=True, exist_ok=True)
    raw = run / "games.jsonl"
    with raw.open("rb") as source, gzip.open(destination / "games.jsonl.gz", "wb") as archive:
        while chunk := source.read(1024 * 1024):
            archive.write(chunk)
    with raw.open("rb") as raw_input:
        raw_hash = hashlib.file_digest(raw_input, "sha256").hexdigest()
    summary = {
        "dataset": args.name, "source_run": run.relative_to(project).as_posix(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip(),
        "metadata": json.loads((run / "metadata.json").read_text(encoding="utf-8")),
        "wall_seconds": args.wall_seconds,
        "raw_sha256": raw_hash,
        "cohorts": cohorts,
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (destination / "aggregates.csv").open("w", encoding="utf-8", newline="") as output:
        fields = ["cohort", "game", "player_index", "variant", "rollout", "c", "iterations",
                  "wins", "draws", "losses", "normal_games", "technical_losses",
                  "win_rate", "score_rate", "mean_think_ms", "median_think_ms"]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for cohort_index, cohort in enumerate(cohorts):
            for player_index, stats in enumerate(cohort["players"]):
                player = stats["player"]
                params = player.get("params", {})
                writer.writerow({
                    "cohort": cohort_index, "game": cohort["config"]["game"]["name"],
                    "player_index": player_index, "variant": params.get("uct_variant", ""),
                    "rollout": params.get("rollout_policy", ""), "c": params.get("c", ""),
                    "iterations": player["budget"].get("iterations", ""),
                    **{f: stats[f] for f in fields[7:]}})
    for cohort in cohorts:
        challenger = cohort["players"][1]
        print(args.name, cohort["config"]["game"]["name"],
              challenger["player"]["params"], challenger["player"]["budget"],
              {k: challenger[k] for k in ("wins", "draws", "losses", "score_rate")},
              "technical_games", cohort["technical_games"], flush=True)


if __name__ == "__main__":
    main()
