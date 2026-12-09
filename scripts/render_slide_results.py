"""Export readable Beamer figures from the paper's verified Pure NNUE results."""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.render_paper_results import ROOT, load, save


def main():
    study = json.loads((ROOT / "data/pure_nnue_study.json").read_text())
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 12, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, game, title in zip(axes, ("ttt", "gomoku"), ("Tic-tac-toe", "Gomoku")):
        reference = load(f"h_validation_{game}")["cohorts"][0]
        pure = load(f"p_neural_pairs_{game}")["cohorts"]
        matrix = np.full((3, 3), np.nan)
        for i, j, c in [(0, 1, reference)] + [(i, 2, c) for i, c in enumerate(pure)]:
            assert c["games"] == 50 and c["technical_games"] == 0
            for p in c["players"]:
                assert p["first_games"] == p["second_games"] == 25
            matrix[i, j], matrix[j, i] = [100*p["score_rate"] for p in c["players"]]
            assert abs(matrix[i, j]+matrix[j, i]-100) < 1e-8
        labels = ["AB", "MCTS", "Pure NNUE"]
        ax.imshow(np.ma.masked_invalid(matrix), cmap="Blues", vmin=0, vmax=100)
        ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
               title=f"{title}: row score (%)")
        ax.tick_params(length=0)
        for i in range(3):
            for j in range(3):
                value = matrix[i, j]
                ax.text(j, i, "--" if np.isnan(value) else f"{value:.0f}%",
                        ha="center", va="center", color="white" if value > 60 else "black")
    save(fig, "slides_pure_scores")
    fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
    x = np.arange(2)
    for key, offset, label, color in (("old", -.18, "Hybrid NNUE", "#9c7f59"),
                                      ("new", .18, "Pure NNUE", "#217a43")):
        values = [100*c[key]["score_rate"] for c in study["games"]["gomoku"]["comparisons"]]
        bars = ax.bar(x+offset, values, width=.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.0f%%")
    ax.set(xticks=x, xticklabels=["vs Alpha-beta", "vs MCTS"], ylim=(0, 110), ylabel="Score rate (%)")
    ax.legend(fontsize=10, loc="upper right")
    save(fig, "slides_pure_gain")
    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
    for i, (name, estimate) in enumerate(study["external_elo"].items()):
        assert estimate["elo"] is not None and estimate["games"] == 50
        value = estimate["elo"]
        ax.errorbar(value, 2-i, xerr=estimate["ci95"], fmt="o", capsize=5, color="#256b9c")
        ax.annotate(f"{value:.0f}", (value, 2-i), xytext=(4, 10), textcoords="offset points")
    ax.set(yticks=range(3), yticklabels=list(study["external_elo"])[::-1], ylim=(-.5, 2.6),
           xlabel="Estimated Elo (Gomocup Freestyle15)")
    ax.grid(axis="x", alpha=.2)
    save(fig, "slides_gomoku_elo")


if __name__ == "__main__":
    main()
