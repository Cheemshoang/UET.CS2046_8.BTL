"""Render complete heuristic-tree cohorts for the paper."""

import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.render_paper_results import load, save, score_interval, tuning, write_table

ROOT = Path(__file__).resolve().parents[1] / "paper"


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    required = ["h_ablation_gomoku", "h_xiangqi_ab", "h_xiangqi_rollout"]
    required += [f"h_{stage}_{game}" for game in ("ttt", "gomoku")
                 for stage in ("tune", "validation", "variants", "rollout", "neural_pairs")]
    datasets = {name: load(name) for name in required}
    missing = [name for name, data in datasets.items() if data is None]
    if missing:
        raise ValueError(f"Incomplete study: {missing}")
    for game in ("ttt", "gomoku"):
        tuning(f"h_tune_{game}", f"heuristic_{game}")

    ablation = datasets["h_ablation_gomoku"]["cohorts"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
    labels, scores, rows = [], [], []
    for cohort in ablation:
        player = cohort["config"]["players"][1]
        params, stats = player["params"], cohort["players"][1]
        labels.append(f"{params['tree_policy']}\n{params['rollout_policy']}")
        scores.append(100 * stats["score_rate"])
        rows.append(f"{params['tree_policy']} & {params['rollout_policy']} & "
                    f"{stats['wins']} & {stats['draws']} & {stats['losses']} & "
                    f"{100 * stats['score_rate']:.1f} & {stats['mean_think_ms']:.0f} " + r"\\")
    ax.bar(labels, scores, color=["#8796a5", "#8796a5", "#256b9c", "#256b9c"])
    ax.set(ylabel="MCTS score rate (%)", ylim=(0, 105), xlabel="Tree policy / rollout")
    ax.grid(axis="y", alpha=0.2)
    save(fig, "heuristic_ablation")
    write_table("heuristic_ablation_rows", "llrrrrr",
                r"Tree & Rollout & W & D & L & SR (\%) & ms/move", rows)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), layout="constrained")
    variant_rows = []
    for game, ax in zip(("ttt", "gomoku"), axes):
        cohorts = datasets[f"h_variants_{game}"]["cohorts"]
        names, values, errors = [], [], []
        for cohort in cohorts:
            stats = cohort["players"][1]
            name = cohort["config"]["players"][1]["params"]["uct_variant"]
            low, high = score_interval(stats)
            names.append(name.replace("_", "\n"))
            values.append(100 * stats["score_rate"])
            errors.append((100 * (stats["score_rate"] - low), 100 * (high - stats["score_rate"])))
            variant_rows.append(f"{game} & {name.replace('_', ' ')} & "
                                f"{stats['wins']} & {stats['draws']} & {stats['losses']} & "
                                f"{100 * stats['score_rate']:.1f} " + r"\\")
        ax.bar(names, values, yerr=np.array(errors).T, capsize=2, color="#256b9c")
        ax.set(title="Tic-tac-toe" if game == "ttt" else "Gomoku", ylim=(0, 105), ylabel="Score rate (%)")
        ax.tick_params(axis="x", labelsize=6)
    save(fig, "heuristic_variants")
    write_table("heuristic_variant_rows", "llrrrr", r"Game & Variant & W & D & L & SR (\%)", variant_rows)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5), layout="constrained")
    for game, ax in zip(("ttt", "gomoku"), axes):
        score = np.full((3, 3), np.nan)
        base = datasets[f"h_validation_{game}"]["cohorts"][0]
        pairs = [(0, 1, base), (0, 2, datasets[f"h_neural_pairs_{game}"]["cohorts"][0]),
                 (1, 2, datasets[f"h_neural_pairs_{game}"]["cohorts"][1])]
        for i, j, cohort in pairs:
            score[i, j] = 100 * cohort["players"][0]["score_rate"]
            score[j, i] = 100 * cohort["players"][1]["score_rate"]
        ax.imshow(score, vmin=0, vmax=100, cmap="Blues")
        for i in range(3):
            for j in range(3):
                label = "--" if i == j else f"{score[i, j]:.0f}%"
                ax.text(j, i, label, ha="center", va="center",
                        color="white" if i != j and score[i, j] > 60 else "black")
        labels = ["Alpha-beta", "MCTS heuristic", "PVS + NNUE"]
        ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
               title="Tic-tac-toe" if game == "ttt" else "Gomoku", xlabel="Opponent")
        ax.tick_params(labelsize=7)
    save(fig, "heuristic_three_engines")

    # A recorded held-out decision supplies the root-statistics table.
    raw = ROOT / "data/experiments/h_validation_gomoku/games.jsonl.gz"
    with gzip.open(raw, "rt", encoding="utf-8") as source:
        match = json.loads(next(source))
    turn = next(t for t in match["moves"] if "iterations" in t["metrics"])
    rows = []
    for candidate in turn["metrics"]["candidates"]:
        rows.append(f"{tuple(candidate['move'])} & {candidate['wins']:.1f} & "
                    f"{candidate['visits']} & {candidate['score']:.3f} & "
                    f"{candidate['uct']:.3f} " + r"\\")
    write_table("heuristic_root_rows", "lrrrr", r"Move & $W_i$ & $N_i$ & $Q_i$ & UCT", rows)
    (ROOT / "data/heuristic_root_example.json").write_text(
        json.dumps({"seed": match["seed"], "turn": turn}, indent=2) + "\n")
    total = sum(c["games"] for data in datasets.values() for c in data["cohorts"])
    summary = {"games": total, "datasets": {n: d["source_run"] for n, d in datasets.items()}}
    (ROOT / "data/heuristic_study.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Rendered {total} verified games")


if __name__ == "__main__":
    main()
