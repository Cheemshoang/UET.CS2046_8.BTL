"""Render complete heuristic-tree cohorts for the paper."""

import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.render_paper_results import load, save, score_interval, tuning, write_table
from src.games.registry import create_game

ROOT = Path(__file__).resolve().parents[1] / "paper"


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    required = ["h_ablation_gomoku"]
    required += [f"h_{stage}_{game}" for game in ("ttt", "gomoku")
                 for stage in ("tune", "validation", "variants", "rollout", "neural_pairs")]
    datasets = {name: load(name) for name in required}
    missing = [name for name, data in datasets.items() if data is None]
    if missing:
        raise ValueError(f"Incomplete study: {missing}")
    tuning("h_tune_ttt", "heuristic_ttt")
    tuning("h_tune_gomoku", "heuristic_gomoku", legend_location="lower left", win_only=True)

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
    bars = ax.bar(labels, scores, color=["#8796a5", "#8796a5", "#256b9c", "#256b9c"])
    ax.bar_label(bars, labels=[f"{value:.0f}%" for value in scores], padding=2)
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
            game_label = "TTT" if game == "ttt" else "Gomoku"
            variant_rows.append(f"{game_label} & {name.replace('_', ' ')} & "
                                f"{stats['wins']} & {stats['draws']} & {stats['losses']} & "
                                f"{100 * stats['score_rate']:.1f} " + r"\\")
        ax.bar(names, values, yerr=np.array(errors).T, capsize=2, color="#256b9c")
        ax.set(title="Tic-tac-toe" if game == "ttt" else "Gomoku", ylim=(0, 105), ylabel="Score rate (%)")
        ax.tick_params(axis="x", labelsize=6)
    save(fig, "heuristic_variants")
    write_table("heuristic_variant_rows", "llrrrr", r"Game & Variant & W & D & L & SR (\%)", variant_rows)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5), layout="constrained")
    fig.suptitle("Row player's score rate (%)", fontsize=9)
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
        depth = base["config"]["players"][0]["budget"]["depth"]
        iterations = base["config"]["players"][1]["budget"]["iterations"]
        labels = [f"AB\nd{depth}", f"MCTS\nI={iterations}",
                  "PVS-NNUE\nd9" if game == "ttt" else "PVS-NNUE\nd4"]
        ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
               title="Tic-tac-toe" if game == "ttt" else "Gomoku", xlabel="Opponent")
        ax.tick_params(labelsize=7)
    save(fig, "heuristic_three_engines")

    # A recorded held-out decision supplies the root-statistics table.
    raw = ROOT / "data/experiments/h_validation_gomoku/games.jsonl.gz"
    with gzip.open(raw, "rt", encoding="utf-8") as source:
        match = json.loads(next(source))
    turn = next(t for t in match["moves"] if "iterations" in t["metrics"])
    game = create_game(match["game"])
    state = game.initial_state()
    for previous in match["moves"]:
        if previous is turn:
            break
        state = game.apply_move(state, previous["move"])
    rows = []
    for candidate in turn["metrics"]["candidates"]:
        rows.append(f"{tuple(candidate['move'])} & {candidate['wins']:.1f} & "
                    f"{candidate['visits']} & {candidate['score']:.3f} & "
                    f"{candidate['uct']:.3f} " + r"\\")
    write_table("heuristic_root_rows", "lrrrr", r"Move & $W_i$ & $N_i$ & $Q_i$ & UCT", rows)
    (ROOT / "data/heuristic_root_example.json").write_text(
        json.dumps({"seed": match["seed"], "board_before": state.board,
                    "to_move": state.to_move, "turn": turn}, indent=2) + "\n")
    for name in ("h_xiangqi_ab", "h_xiangqi_rollout"):
        data = load(name)
        if data is None:
            print(f"Core figures rendered. Waiting for {name} before writing the full results.")
            return
        datasets[name] = data
    xi_stats = [datasets[name]["cohorts"][0]["players"][1]
                for name in ("h_xiangqi_ab", "h_xiangqi_rollout")]
    fig, ax = plt.subplots(figsize=(3.5, 1.9), layout="constrained")
    positions = np.arange(2)
    left = np.zeros(2)
    for field, label, color in (("wins", "Win", "#78a8c7"),
                                ("draws", "Draw", "#c9c9c9"),
                                ("losses", "Loss", "#e2ad78")):
        values = [s[field] for s in xi_stats]
        bars = ax.barh(positions, values, left=left, label=label, color=color)
        ax.bar_label(bars, labels=[str(value) if value else "" for value in values],
                     label_type="center", fontsize=7)
        left += values
    ax.set(yticks=positions, yticklabels=["MCTS vs AB d3", "Heuristic vs random"],
           xlim=(0, 50), xlabel="Games (50 per comparison)")
    ax.invert_yaxis()
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    save(fig, "heuristic_xiangqi")
    total = sum(c["games"] for data in datasets.values() for c in data["cohorts"])
    weights = {}
    for game in ("ttt", "gomoku"):
        path = ROOT.parent / f"src/neural/weights/nnue_{game}.nnue"
        weights[path.relative_to(ROOT.parent).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = {"games": total, "datasets": {n: d["source_run"] for n, d in datasets.items()},
               "nnue_weights_sha256": weights}
    engine_paths = list((ROOT.parent / "src").rglob("*.py"))
    engine_paths += [ROOT.parent / "cpp/engine.cpp", ROOT.parent / "src/neural/cpp_engine.dll"]
    summary["engine_sha256"] = {
        path.relative_to(ROOT.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in engine_paths
    }
    (ROOT / "data/heuristic_study.json").write_text(json.dumps(summary, indent=2) + "\n")

    selected = {game: datasets[f"h_validation_{game}"]["cohorts"][0]
                for game in ("ttt", "gomoku")}
    gomoku = selected["gomoku"]
    settings = gomoku["config"]["players"][1]
    stats = gomoku["players"][1]
    tune_scores = [100 * c["players"][1]["win_rate"]
                   for c in datasets["h_tune_gomoku"]["cohorts"]]
    verification = sorted((ROOT / "data/experiments/h_verification_ttt").glob("*/verification.json"))[-1]
    verified = json.loads(verification.read_text())[0]
    xiangqi = datasets["h_xiangqi_ab"]["cohorts"][0]["players"][1]
    xi_rollout = datasets["h_xiangqi_rollout"]["cohorts"][0]["players"][1]
    ttt_settings = selected["ttt"]["config"]["players"][1]
    assert all(c["players"][1]["draws"] == 50 for c in datasets["h_tune_ttt"]["cohorts"])
    text = r"""\subsection{Heuristic-Tree Parameter Sensitivity}
All 12 Tic-tac-toe configurations drew all 50 games against depth-nine
alpha-beta. """
    text += (f"The selection rule chose $c={ttt_settings['params']['c']:g}$, "
             f"$I={ttt_settings['budget']['iterations']}$.\n")
    text += (f"Gomoku tuning win rates ranged from {min(tune_scores):.0f}\\% to "
             f"{max(tune_scores):.0f}\\%. The selected configuration used "
             f"$c={settings['params']['c']:g}$ and $I={settings['budget']['iterations']}$, "
             f"then scored {stats['wins']} wins, {stats['draws']} draws, and "
             f"{stats['losses']} losses on 50 fresh evaluation games.\n")
    low_budget = [c["players"][1] for c in datasets["h_tune_gomoku"]["cohorts"]
                  if c["config"]["players"][1]["budget"]["iterations"] == 100]
    text += ("At 100 iterations, root children were revisited in "
             f"{sum(s['root_revisit_decisions'] for s in low_budget)}/"
             f"{sum(s['mcts_decisions'] for s in low_budget)} decisions.\n")
    text += r"""
\begin{figure}[t]\centering
\includegraphics[width=\columnwidth]{tuning_heuristic_gomoku}
\caption{Gomoku with heuristic tree filtering and rollout cutoff four.
Each point uses 50 games against depth-two alpha-beta.}
\end{figure}
\subsection{Separating Tree Filtering and Rollout}
Table~\ref{tab:treeablation} fixes $c=0.25$, $I=1000$, rollout cutoff four,
and the depth-two alpha-beta opponent. Each row has 25 games per side.
"""
    ablation_stats = {
        (c["config"]["players"][1]["params"]["tree_policy"],
         c["config"]["players"][1]["params"]["rollout_policy"]): c["players"][1]
        for c in ablation
    }
    text += ("With random rollout, filtering changed wins from "
             f"{ablation_stats['all', 'random']['wins']}/50 to "
             f"{ablation_stats['heuristic', 'random']['wins']}/50. "
             "Heuristic rollout with filtering won "
             f"{ablation_stats['heuristic', 'heuristic']['wins']}/50 games.\n")
    text += r"""
These controlled comparisons identify candidate filtering as the main
change in playing strength within this experiment.
\begin{table}[t]\centering\footnotesize
\caption{Gomoku Tree and Rollout Ablation}\label{tab:treeablation}
\input{tables/heuristic_ablation_rows}
\end{table}
"""
    direct = datasets["h_rollout_gomoku"]["cohorts"][0]["players"][1]
    text += (f"In direct Gomoku play, heuristic rollout recorded {direct['wins']} wins, "
             f"{direct['draws']} draws, and {direct['losses']} losses against random rollout, "
             "with the selected exploration constant and iteration budget. "
             "Both players used the same heuristic tree filter and cutoff four.\n")
    direct_ttt = datasets["h_rollout_ttt"]["cohorts"][0]["players"][1]
    text += (f"The Tic-tac-toe rollout comparison gave heuristic rollout "
             f"{direct_ttt['wins']} wins, {direct_ttt['draws']} draws, "
             f"and {direct_ttt['losses']} losses.\n")
    text += r"""
\subsection{UCT Variants}
The five variants use the selected parameters and heuristic filtering,
with 50 fresh games per row (Table~\ref{tab:newvariants}).
\begin{table}[t]\centering\footnotesize
\caption{Heuristic-Tree MCTS Variants Against Alpha-Beta. TTT denotes Tic-tac-toe.}\label{tab:newvariants}
\input{tables/heuristic_variant_rows}
\end{table}
\subsection{Three-Engine Comparison}
The round robin compares alpha-beta, heuristic-tree MCTS, and PVS--NNUE
in 50 games per pairing, with 25 games per side. Figure~\ref{fig:threeengines} shows each
row player's score rate against the column opponent. Search budgets
appear in the labels. Thinking time is measured separately.
"""
    neural_pair = datasets["h_neural_pairs_gomoku"]["cohorts"][1]["players"]
    neural_ab = datasets["h_neural_pairs_gomoku"]["cohorts"][0]["players"][1]
    text += (f"On Gomoku, MCTS won {neural_pair[0]['wins']}/50 games against PVS--NNUE, "
             f"which won {neural_ab['wins']}/50 against alpha-beta. "
             f"In the MCTS--NNUE pairing, mean thinking times were "
             f"{neural_pair[0]['mean_think_ms']:.0f} ms and "
             f"{neural_pair[1]['mean_think_ms']:.0f} ms per move, respectively.\n")
    text += r"\subsection{Policy Verification and Root Statistics}" + "\n"
    text += (f"Exhaustive opponent-reply traversal checked {verified['total_reachable_states']} "
             f"reachable states and found {verified['total_terminal_losses']} losing terminal states "
             "for the selected Tic-tac-toe policy, resetting seed 42 at every decision. "
             "This result applies to the fixed policy from the empty board, for both sides.\n")
    text += r"""
\begin{table}[t]\centering\footnotesize
\caption{First Held-Out Gomoku MCTS Decision, Seed 130042}
\input{tables/heuristic_root_rows}
\end{table}
The root table uses zero-based coordinates. Its visit counts sum to the
iteration budget, and the played move has the largest visit count.
\subsection{Xiangqi Extension}
"""
    text += (f"With heuristic filtering, MCTS recorded {xiangqi['wins']} wins, "
             f"{xiangqi['draws']} draws, and {xiangqi['losses']} losses against depth-three "
             "alpha-beta at 64 iterations and rollout cutoff eight. "
             f"In direct rollout play it recorded {xi_rollout['wins']} wins, "
             f"{xi_rollout['draws']} draws, and {xi_rollout['losses']} losses "
             "against random rollout, with filtering enabled for both players. "
             "Each comparison uses 50 side-balanced games.\n")
    (ROOT / "heuristic_results.tex").write_text(text, encoding="utf-8")
    print(f"Rendered {total} verified games")


if __name__ == "__main__":
    main()
