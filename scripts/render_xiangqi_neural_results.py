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
        "The 8.5-hour checkpoint uses PVS depth four, quiescence and top-16 "
        "candidates. Opponents remain AB depth three and heuristic-tree MCTS "
        "($c=1.4$, 64 iterations, cutoff eight), with the 120-capture-free-ply "
        "limit and 120-second turn timeout. "
        f"Pure NNUE wins {a['wins']}/50 against AB and {b['wins']}/50 against MCTS "
        "(Table~\\ref{tab:xiangqi-neural}); all 100 replays pass without "
        "technical failures. Figure~\\ref{fig:xiangqi-three} includes the earlier "
        "50-game AB--MCTS reference. These are configured-budget results.\n"
        "\\begin{table}[t]\\centering\\footnotesize\n"
        "\\caption{Pure-NNUE Xiangqi: 50 Games per Opponent}\\label{tab:xiangqi-neural}\n"
        "\\input{tables/xiangqi_neural_rows}\n"
        "\\par\\smallskip $^\\dagger$NNUE/opponent mean ms per encountered move.\n"
        "\\end{table}\n"
        "\\begin{figure}[t]\\centering\n"
        "\\includegraphics[width=\\columnwidth]{xiangqi_three_engines}\n"
        "\\caption{Xiangqi row-player scores, 50 games per pairing, 25 per side; "
        "AB--MCTS is the earlier reference.}\n"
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
    previous_path = ROOT / "data/xiangqi_neural_study.json"
    if previous_path.exists():
        provenance["sha256"] = json.loads(previous_path.read_text())["sha256"]
    (ROOT / "data/xiangqi_neural_study.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
