"""Render the side-balanced Xiangqi NNUE follow-up from replay-verified logs."""

import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.render_paper_results import ROOT, load, save, write_table


def main():
    neural = load("h_neural_pairs_xiangqi")
    baseline = load("h_xiangqi_ab")
    if neural is None or baseline is None:
        raise ValueError("Both verified Xiangqi datasets are required")
    cohorts = neural["cohorts"]
    assert len(cohorts) == 2
    rows, scores = [], np.full((3, 3), np.nan)
    old = baseline["cohorts"][0]
    scores[0, 1] = 100 * old["players"][0]["score_rate"]
    scores[1, 0] = 100 * old["players"][1]["score_rate"]
    weights = Path(cohorts[0]["config"]["players"][1]["params"]["nnue_weights"])
    weight_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    manifest = json.loads((weights.parent / "manifest.json").read_text())
    checkpoint = next(w for w in manifest["weights"] if w["dest"] == weights.name)
    assert checkpoint["sha256"] == weight_hash
    native_decisions = 0
    with gzip.open(ROOT / "data/experiments/h_neural_pairs_xiangqi/games.jsonl.gz", "rt") as raw:
        for line in raw:
            match = json.loads(line)
            side = 1 if match["player_order"][0] == 1 else -1
            for turn in match["moves"]:
                if turn["player"] == side:
                    assert turn["metrics"]["backend"] == "cpp17"
                    assert turn["metrics"]["eval_mode"] == "pure_nnue"
                    native_decisions += 1
    for i, cohort in enumerate(cohorts):
        assert cohort["games"] == 50 and cohort["technical_games"] == 0
        assert cohort["config"]["players"][0] == old["config"]["players"][i]
        assert cohort["config"]["players"][1] == cohorts[0]["config"]["players"][1]
        stats, opponent = cohort["players"][1], cohort["players"][0]
        assert (stats["first_games"], stats["second_games"]) == (25, 25)
        scores[2, i] = 100 * stats["score_rate"]
        scores[i, 2] = 100 * opponent["score_rate"]
        label = "AB d3" if i == 0 else "MCTS I64"
        rows.append(f"{label} & {stats['wins']} & {stats['draws']} & {stats['losses']} & "
                    f"{100 * stats['score_rate']:.1f} & "
                    f"{stats['mean_think_ms']:.0f}/{opponent['mean_think_ms']:.0f} " + r"\\")
    write_table("xiangqi_neural_rows", "lrrrrr",
                r"Opponent & W & D & L & SR (\%) & ms/move$^\dagger$", rows)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
    ax.imshow(np.ma.masked_invalid(scores), vmin=0, vmax=100, cmap="Blues")
    labels = ["Alpha-beta\ndepth 3", "MCTS\n64 iterations", "PureNNUE\nPVS depth 4"]
    ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels)
    ax.tick_params(length=0, labelsize=7)
    for i in range(3):
        for j in range(3):
            value = scores[i, j]
            ax.text(j, i, "--" if np.isnan(value) else f"{value:.0f}%",
                    ha="center", va="center", color="white" if value > 60 else "black")
    ax.set_title("Xiangqi: row player's score rate", fontsize=9)
    save(fig, "xiangqi_three_engines")
    a, b = [c["players"][1] for c in cohorts]
    text = (
        "\\subsection{Xiangqi with Pure NNUE}\\label{sec:xiangqi-neural}\n"
        "The follow-up adds 100 games, 50 against each fixed opponent and 25 per side. "
        "It uses the 8.5-hour checkpoint selected before this evaluation, PVS depth four, "
        "quiescence, and a nominal top-16 candidate cap. "
        "Alpha-beta retains depth three; MCTS retains heuristic tree filtering and rollout, "
        "$c=1.4$, 64 iterations, and cutoff eight. "
        "The 120 capture-free-ply limit and 120-second turn timeout are unchanged.\n\n"
        "\\begin{table}[t]\\centering\\footnotesize\n"
        "\\caption{Pure-NNUE Xiangqi Results, 50 Games per Opponent}\\label{tab:xiangqi-neural}\n"
        "\\input{tables/xiangqi_neural_rows}\n"
        "\\par\\smallskip $^\\dagger$Mean time for NNUE/opponent, measured in their encountered positions.\n"
        "\\end{table}\n"
        f"Pure NNUE recorded {a['wins']} wins, {a['draws']} draws, and {a['losses']} losses "
        f"against alpha-beta, and {b['wins']} wins, {b['draws']} draws, and {b['losses']} losses "
        "against MCTS. All 100 games passed replay validation with no technical failures. "
        "Figure~\\ref{fig:xiangqi-three} combines these pairings with the earlier "
        "50-game alpha-beta--MCTS reference. These are configured-depth/iteration comparisons; "
        "they do not establish equal-time strength or isolate the effect of training alone.\n"
        "\\begin{figure}[t]\\centering\n"
        "\\includegraphics[width=\\columnwidth]{xiangqi_three_engines}\n"
        "\\caption{Xiangqi three-engine comparison. Each cell uses 50 games, 25 per side. "
        "The alpha-beta--MCTS pairing is the earlier reference; the two Pure-NNUE pairings are fresh.}\n"
        "\\label{fig:xiangqi-three}\\end{figure}\n"
    )
    (ROOT / "xiangqi_neural_results.tex").write_text(text, encoding="utf-8")
    paths = [weights, Path("cpp/engine.cpp"), Path("src/neural/cpp_engine.dll"),
             Path("src/neural/cpp_bridge.py"), Path("src/strategies/minimax.py"),
             Path("src/strategies/mcts.py"), Path("configs/paper/heuristic/h_neural_pairs_xiangqi.json")]
    provenance = {"games": 100, "source_commit": neural["source_commit"],
                  "baseline_dataset": "h_xiangqi_ab", "checkpoint": checkpoint,
                  "native_pure_nnue_decisions": native_decisions,
                  "sha256": {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  "cohorts": cohorts}
    (ROOT / "data/xiangqi_neural_study.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
