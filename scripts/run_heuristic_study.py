"""Run and replay-check the heuristic-tree MCTS study with resumable datasets."""

import copy
import json
import subprocess
import sys
import time
from pathlib import Path

from src.simulation.config import expand_config_data

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/paper/heuristic"
DATA = ROOT / "paper/data/experiments"
VARIANTS = ["standard", "no_sqrt", "no_log", "ucb1_tuned", "progressive_bias"]


def run_dataset(name, config):
    path = CONFIGS / f"{name}.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    summary_path = DATA / name / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        inputs = config if isinstance(config, list) else [config]
        expected = [resolved for item in inputs for resolved in expand_config_data(item)]
        if expected != [cohort["config"] for cohort in summary["cohorts"]]:
            raise ValueError(f"Cached configuration differs in {name}")
        if any(c["technical_games"] for c in summary["cohorts"]):
            raise ValueError(f"Technical failures in {name}")
        return summary
    output = ROOT / "runs/heuristic" / name
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    # Reuse a completed raw run if aggregation was interrupted.
    complete = sorted(output.glob("*/report.html"))
    if complete:
        run = complete[-1].parent
        wall_seconds = None
    else:
        subprocess.run(
            [sys.executable, "-m", "src.cli", "run", str(path),
             "--output", str(output), "--jobs", "4"], cwd=ROOT, check=True,
        )
        run = max(output.glob("*/report.html"), key=lambda p: p.stat().st_mtime).parent
        wall_seconds = time.perf_counter() - started
    command = [sys.executable, "-m", "scripts.summarize_paper_run", str(run), name]
    if wall_seconds is not None:
        command.extend(["--wall-seconds", str(wall_seconds)])
    subprocess.run(command, cwd=ROOT, check=True)
    summary = json.loads(summary_path.read_text())
    if any(c["technical_games"] for c in summary["cohorts"]):
        raise ValueError(f"Technical failures in {name}")
    print("DATASET COMPLETE", name, flush=True)
    return summary


def base(game, seed):
    source = "e2_tune_ttt" if game == "ttt" else "e3_tune_gomoku"
    config = json.loads((ROOT / "configs/paper" / f"{source}.json").read_text())
    config.pop("sweep")
    config["seed"] = seed
    config["players"][1]["params"].update(
        tree_policy="heuristic", rollout_policy="heuristic",
        max_rollout_steps=9 if game == "ttt" else 4,
    )
    return config


def select(summary):
    def ranking(cohort):
        player = cohort["config"]["players"][1]
        c = player["params"]["c"]
        return (-cohort["players"][1]["score_rate"],
                player["budget"]["iterations"], abs(c - 1.4), c)
    return copy.deepcopy(min(summary["cohorts"], key=ranking)["config"])


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    # Confirm the previously selected dev2 configuration on fresh balanced seeds.
    ablation = base("gomoku", 120042)
    ablation["players"][1]["params"]["c"] = 0.25
    ablation["players"][1]["budget"]["iterations"] = 1000
    ablation["sweep"] = {
        "players.1.params.tree_policy": ["all", "heuristic"],
        "players.1.params.rollout_policy": ["random", "heuristic"],
    }
    run_dataset("h_ablation_gomoku", ablation)
    for game in ("ttt", "gomoku"):
        tune = base(game, 110042)
        tune["sweep"] = {
            "players.1.params.c": [0.5, 1.0, 1.4, 2.0],
            "players.1.budget.iterations": [100, 1000, 5000],
        }
        chosen = select(run_dataset(f"h_tune_{game}", tune))
        chosen["seed"] = 130042
        run_dataset(f"h_validation_{game}", chosen)
        variants = copy.deepcopy(chosen)
        variants["seed"] = 140042
        variants["sweep"] = {"players.1.params.uct_variant": VARIANTS}
        run_dataset(f"h_variants_{game}", variants)
        rollout = copy.deepcopy(chosen)
        rollout["seed"] = 150042
        random_bot = copy.deepcopy(rollout["players"][1])
        random_bot["name"] = "MCTS random rollout"
        random_bot["params"]["rollout_policy"] = "random"
        rollout["players"] = [random_bot, rollout["players"][1]]
        run_dataset(f"h_rollout_{game}", rollout)
        neural = copy.deepcopy(chosen["players"][0])
        neural["name"] = "PVS + NNUE"
        neural["params"].update(pvs=True, quiescence=True, eval_mode="nnue", use_tt=True)
        neural["budget"].update(depth=9 if game == "ttt" else 4, timeout_seconds=120)
        pairings = []
        for index, players in enumerate((
            [chosen["players"][0], neural],
            [chosen["players"][1], neural],
        )):
            match = copy.deepcopy(chosen)
            match["players"] = copy.deepcopy(players)
            match["seed"] = 160042 + index * 1000
            pairings.append(match)
        run_dataset(f"h_neural_pairs_{game}", pairings)
        if game == "ttt":
            from src.analysis.verify_ttt import run_ttt_verification
            bot = chosen["players"][1]
            destination = DATA / "h_verification_ttt"
            destination.mkdir(exist_ok=True)
            certificate = run_ttt_verification(
                suite=[dict(label="Heuristic-tree MCTS", strategy="mcts",
                            params=bot["params"], budget=bot["budget"])],
                seed=42, output=str(destination),
            )
            print("VERIFIED", certificate, flush=True)
    for source, name, seed in (
        ("e7_xiangqi_ab", "h_xiangqi_ab", 170042),
        ("e8_xiangqi_rollout", "h_xiangqi_rollout", 171042),
    ):
        cfg = json.loads((ROOT / "configs/paper" / f"{source}.json").read_text())
        cfg["seed"] = seed
        for player in cfg["players"]:
            if player["strategy"].endswith(":MCTSAgent"):
                player["params"]["tree_policy"] = "heuristic"
        run_dataset(name, cfg)
    print("HEURISTIC STUDY COMPLETE", flush=True)


if __name__ == "__main__":
    main()
