"""Compare NNUE upgrades and estimate Gomoku Elo against published anchors."""

import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.evaluate_external_elo import fit_anchored_mle_elo_with_ci
from scripts.render_paper_results import ROOT, load, save, write_table
from scripts.run_gomocup_study import configurations_for
from scripts.evaluate_milestones import fit_bradley_terry_elo
from scripts.run_xiangqi_elo_study import configurations as xiangqi_configurations


def ratings(results):
    """Do not invent a finite Elo when all observed results are wins or losses."""
    points, total = sum(w for w, n, r in results), sum(n for w, n, r in results)
    if not total:
        raise ValueError("No completed calibration games")
    if points in (0, total):
        all_wins = points == total
        lo, hi = -4000., 8000.
        for _ in range(80):
            mid = (lo + hi) / 2
            probability = 1.
            for _, n, opponent in results:
                p = 1 / (1 + 10 ** ((opponent - mid) / 400))
                probability *= (p if all_wins else 1-p) ** n
            if (probability < .05) == all_wins:
                lo = mid
            else:
                hi = mid
        return {"elo": None, "bound": round((lo+hi)/2, 1),
                "direction": "lower" if all_wins else "upper", "games": total}
    elo, ci = fit_anchored_mle_elo_with_ci(results)
    return {"elo": elo, "ci95": ci, "games": total}


def external_ratings():
    data = load("p_gomocup_gomoku_200")
    snapshot = json.loads((ROOT / "data/gomocup_anchors.json").read_text())
    if data is None or len(data["cohorts"]) != 4:
        raise ValueError("Missing complete Gomocup calibration")
    assert [c["config"] for c in data["cohorts"]] == configurations_for(snapshot["anchors"])
    raw = gzip.decompress((ROOT / "data/experiments/p_gomocup_gomoku_200/games.jsonl.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == data["raw_sha256"]
    for line in raw.splitlines():
        match = json.loads(line)
        assert match["reason"] == "normal"
        assert not any(turn["metrics"].get("fallback") for turn in match["moves"])
    result = {}
    for name, indices in (("Alpha-beta", [0]), ("MCTS", [1]), ("Pure NNUE", [2])):
        observations = []
        for j, index in enumerate(indices):
            anchor = snapshot["anchors"][j]
            c = data["cohorts"][index]
            assert c["games"] == 50 and c["technical_games"] == 0
            assert c["config"]["players"][1]["params"]["official_elo"] == anchor["official_elo"]
            stats = c["players"][0]
            assert stats["first_games"] == stats["second_games"] == 25
            observations.append((stats["wins"] + .5*stats["draws"], c["games"], anchor["official_elo"]))
        result[name] = ratings(observations)
    return result, data, snapshot


def other_ratings():
    baseline, pure = load("h_validation_ttt"), load("p_neural_pairs_ttt")
    scores, games = {}, {}
    edges = [(0, 1, baseline["cohorts"][0])] + [(i, 2, c) for i, c in enumerate(pure["cohorts"])]
    for i, j, c in edges:
        for a, b, s in ((i, j, c["players"][0]), (j, i, c["players"][1])):
            scores[a, b], games[a, b] = s["wins"]+.5*s["draws"], c["games"]
    ttt = dict(zip(("Alpha-beta", "MCTS", "Pure NNUE"),
                   fit_bradley_terry_elo(3, scores, games, anchor_idx=0, anchor_elo=1000.)))
    xi = load("p_elo_xiangqi_100")
    if xi is None or len(xi["cohorts"]) != 2:
        raise ValueError("Missing complete 100-game Xiangqi calibration")
    probe = json.loads((ROOT / "data/xiangqi_elo_reference.json").read_text())
    assert [c["config"] for c in xi["cohorts"]] == xiangqi_configurations(probe)
    raw = gzip.decompress((ROOT / "data/experiments/p_elo_xiangqi_100/games.jsonl.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == xi["raw_sha256"]
    for line in raw.splitlines():
        match = json.loads(line)
        assert match["reason"] == "normal"
        assert not any(t["metrics"].get("fallback") for t in match["moves"])
        pure_side = 1 if match["player_order"][0] == 0 else -1
        for turn in match["moves"]:
            if turn["player"] == pure_side:
                assert turn["metrics"]["backend"] == "cpp17"
                assert turn["metrics"]["eval_mode"] == "pure_nnue"
    weight = Path(xi["cohorts"][0]["config"]["players"][0]["params"]["nnue_weights"])
    manifest = json.loads((weight.parent / "manifest.json").read_text())
    checkpoint = next(w for w in manifest["weights"] if w["dest"] == weight.name)
    assert hashlib.sha256(weight.read_bytes()).hexdigest() == checkpoint["sha256"]
    observations, rows = [], []
    for c in xi["cohorts"]:
        assert c["games"] == 50 and c["technical_games"] == 0
        s = c["players"][0]
        assert s["first_games"] == s["second_games"] == 25
        nominal = c["config"]["players"][1]["params"]["target_elo"]
        observations.append((s["wins"]+.5*s["draws"], c["games"], nominal))
        rows.append(f"{nominal} & {s['wins']}/{s['draws']}/{s['losses']} & {100*s['score_rate']:.0f} " + r"\\")
    write_table("xiangqi_elo_rows", "rrr", "Nominal reference Elo & Pure W/D/L & SR (\\%)", rows)
    return ttt, ratings(observations), xi, probe


def verified_followup(game, old):
    data = load(f"p_neural_pairs_{game}")
    if data is None or len(data["cohorts"]) != 2:
        raise ValueError(f"Missing complete Pure NNUE results for {game}")
    weights = Path(data["cohorts"][0]["config"]["players"][1]["params"]["nnue_weights"])
    manifest = json.loads((weights.parent / "manifest.json").read_text())
    checkpoint = next(w for w in manifest["weights"] if w["dest"] == weights.name)
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == checkpoint["sha256"]
    for previous, current in zip(old["cohorts"], data["cohorts"]):
        a, b = previous["config"], current["config"]
        assert current["games"] == 50 and current["technical_games"] == 0
        assert a["game"] == b["game"] and a["seed"] == b["seed"]
        assert a["players"][0] == b["players"][0]
        assert a["players"][1]["budget"] == b["players"][1]["budget"]
        assert (current["players"][1]["first_games"], current["players"][1]["second_games"]) == (25, 25)
    path = ROOT / f"data/experiments/p_neural_pairs_{game}/games.jsonl.gz"
    raw = gzip.decompress(path.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == data["raw_sha256"]
    decisions = 0
    for line in raw.splitlines():
        match = json.loads(line)
        assert match["reason"] == "normal"
        side = 1 if match["player_order"][0] == 1 else -1
        for turn in match["moves"]:
            if turn["player"] == side:
                assert turn["metrics"]["backend"] == "cpp17"
                assert turn["metrics"]["eval_mode"] == "pure_nnue"
                decisions += 1
    return data, checkpoint, decisions


def main():
    verification_path = sorted((ROOT / "data/pure_verification_ttt").glob("*/verification.json"))[-1]
    verification = json.loads(verification_path.read_text())[0]
    ttt_player = load("p_neural_pairs_ttt")["cohorts"][0]["config"]["players"][1]
    assert verification["params"] == ttt_player["params"]
    assert verification["budget"] == ttt_player["budget"]
    assert verification["never_loses"] and verification["total_terminal_losses"] == 0
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.2), layout="constrained")
    report, rows = {}, []
    for game, column, title in (("ttt", 0, "Tic-tac-toe"), ("gomoku", 1, "Gomoku")):
        old, baseline = load(f"h_neural_pairs_{game}"), load(f"h_validation_{game}")
        if old is None or baseline is None:
            raise ValueError(f"Missing reference cohorts for {game}")
        new, checkpoint, decisions = verified_followup(game, old)
        reference = baseline["cohorts"][0]
        matrix = np.full((3, 3), np.nan)
        for i, j, c in [(0, 1, reference)] + [(i, 2, c) for i, c in enumerate(new["cohorts"])]:
            matrix[i, j] = 100 * c["players"][0]["score_rate"]
            matrix[j, i] = 100 * c["players"][1]["score_rate"]
        ax = axes[0, column]
        ax.imshow(np.ma.masked_invalid(matrix), vmin=0, vmax=100, cmap="Blues")
        labels = [f"AB\nd{9 if game == 'ttt' else 2}",
                  f"MCTS\nI={100 if game == 'ttt' else 5000}",
                  f"Pure NNUE\nd{9 if game == 'ttt' else 4}"]
        ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
               title=f"{title}: row score (%)")
        ax.tick_params(length=0, labelsize=7)
        for i in range(3):
            for j in range(3):
                v = matrix[i, j]
                ax.text(j, i, "--" if np.isnan(v) else f"{v:.0f}%", ha="center", va="center",
                        color="white" if v > 60 else "black")
        comparisons = []
        for i, (a, b) in enumerate(zip(old["cohorts"], new["cohorts"])):
            previous, current = a["players"][1], b["players"][1]
            delta = 100 * (current["score_rate"] - previous["score_rate"])
            opponent = "AB" if i == 0 else "MCTS"
            rows.append(f"{'TTT' if game == 'ttt' else 'Gomoku'} & {opponent} & "
                        f"{current['wins']}/{current['draws']}/{current['losses']} & "
                        f"{100*previous['score_rate']:.0f} & {100*current['score_rate']:.0f} & {delta:+.0f} " + r"\\")
            comparisons.append({"opponent": opponent, "old": previous, "new": current,
                                "score_change_percentage_points": delta})
        report[game] = {"checkpoint": checkpoint, "source_commit": new["source_commit"],
                        "raw_sha256": new["raw_sha256"], "native_pure_decisions": decisions,
                        "comparisons": comparisons}
    ax = axes[1, 0]
    gm = report["gomoku"]
    x = np.arange(2)
    for key, offset, label, color in (("old", -.18, "Hybrid", "#9c7f59"),
                                      ("new", .18, "Pure", "#217a43")):
        values = [100*c[key]["score_rate"] for c in gm["comparisons"]]
        bars = ax.bar(x+offset, values, width=.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=7)
    ax.set(xticks=x, xticklabels=["vs Alpha-beta", "vs MCTS"], ylim=(0, 110),
           ylabel="Score rate (%)", title="Gomoku: NNUE upgrade")
    ax.legend(fontsize=7, loc="upper right")
    external, calibration, snapshot = external_ratings()
    pure_reference_stats = [c["players"][0] for c in calibration["cohorts"][2:]]
    pooled_pure = ratings([(s["wins"]+.5*s["draws"], 50, anchor["official_elo"])
                           for s, anchor in zip(pure_reference_stats, snapshot["anchors"])])
    ttt_elo, xi_elo, xi_data, xi_probe = other_ratings()
    elo_rows = []
    for name, indices in (("Alpha-beta", [0]), ("MCTS", [1]), ("Pure NNUE", [2])):
        estimate = external[name]
        scores = [calibration["cohorts"][index]["players"][0] for index in indices]
        cells = [f"{s['wins']}/{s['draws']}/{s['losses']}" for s in scores]
        if estimate["elo"] is None:
            sign = "<" if estimate["direction"] == "upper" else ">"
            cell = f"${sign}{estimate['bound']:.0f}$"
        else:
            cell = f"${estimate['elo']:.0f} \\pm {estimate['ci95']:.0f}$"
        elo_rows.append(f"{name} & {cells[0]} & {cell} " + r"\\")
    write_table("pure_external_elo_rows", "lrr",
                "Player & EULRING W/D/L & Elo (95\\%)", elo_rows)
    ax = axes[1, 1]
    for i, (name, estimate) in enumerate(external.items()):
        value = estimate["elo"]
        if value is None:
            value = estimate["bound"]
            direction = estimate["direction"]
            ax.plot(value, 2-i, "<" if direction == "upper" else ">", color="#256b9c")
            label = ("<" if direction == "upper" else ">") + f"{value:.0f}"
        else:
            ax.errorbar(value, 2-i, xerr=estimate["ci95"], fmt="o", color="#256b9c", capsize=3)
            label = f"{value:.0f}"
        ax.annotate(label, (value, 2-i), xytext=(4, 8), textcoords="offset points", fontsize=7)
    ax.set(yticks=range(3), yticklabels=list(external)[::-1], ylim=(-.5, 2.6),
           xlabel="Estimated Elo (Gomocup Freestyle15)", title="Estimated Gomocup Elo (95%)")
    ax.grid(axis="x", alpha=.2)
    save(fig, "pure_nnue_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.1), layout="constrained")
    ax = axes[0]
    for i, (name, value) in enumerate(ttt_elo.items()):
        ax.plot(value, 2-i, "o", color="#256b9c")
        ax.annotate(f"{value:.0f}", (value, 2-i), xytext=(5, 5), textcoords="offset points", fontsize=7)
    ax.set(yticks=range(3), yticklabels=list(ttt_elo)[::-1], xlim=(950, 1050), ylim=(-.5, 2.6),
           xlabel="Internal Elo (AB fixed at 1000)", title="Tic-tac-toe: all games drawn")
    ax = axes[1]
    value = xi_elo["elo"] if xi_elo["elo"] is not None else xi_elo["bound"]
    label = f"{value:.1f}"
    if xi_elo["elo"] is None:
        sign = "<" if xi_elo["direction"] == "upper" else ">"
        ax.plot(value, 0, sign, color="#217a43")
        label = sign+label
    else:
        ax.errorbar(value, 0, xerr=xi_elo["ci95"], fmt="o", capsize=3, color="#217a43")
    ax.annotate(label, (value, 0), xytext=(5, 8), textcoords="offset points", fontsize=7)
    ax.set(yticks=[0], yticklabels=["Pure NNUE"], ylim=(-.7, .7),
           xlabel="Nominal Fairy-Stockfish UCI_Elo scale", title="Xiangqi: 100 reference games")
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    save(fig, "elo_other_games")
    write_table("pure_nnue_gain_rows", "llrrrr",
                r"Game & Opp. & Pure W/D/L & Hybrid SR & Pure SR & $\Delta$ pp", rows)
    gm = report["gomoku"]
    a, m = [c["new"] for c in gm["comparisons"]]
    old_m = gm["comparisons"][1]["old"]
    change_m = gm["comparisons"][1]["score_change_percentage_points"]
    text = (
        "\\subsection{Pure-NNUE Upgrade}\\label{sec:pure-upgrade}\n"
        "We replace the hybrid checkpoints with Pure NNUE trained for 0.25 hours "
        "on Tic-tac-toe and 7.5 hours on Gomoku. Opponents, search depths (9/4) "
        "and seed schedules stay fixed. All 200 games pass replay checks without "
        "technical failures. All 100 Tic-tac-toe games draw. Checking every legal "
        f"reply visits {verification['total_reachable_states']} states without a loss for Pure NNUE, "
        "starting from the empty board on both sides and resetting seed 42 at "
        "each decision. In Gomoku, Pure NNUE scores "
        f"{100*m['score_rate']:.0f}\\% against MCTS, up from {100*old_m['score_rate']:.0f}\\% "
        f"with hybrid NNUE ({change_m:+.0f} percentage points), "
        f"and {100*a['score_rate']:.0f}\\% against alpha-beta "
        "(Table~\\ref{tab:pure-gain}, Fig.~\\ref{fig:threeengines}).\n"
        "\\begin{table}[t]\\centering\\footnotesize\n"
        "\\caption{NNUE Upgrade: Score Rates (\\%) and Changes (Percentage Points).}"
        "\\label{tab:pure-gain}\n\\input{tables/pure_nnue_gain_rows}\n\\end{table}\n"
        "\\subsection{Elo Calibration}\n"
        "We estimate Gomoku ratings from 50 games per player against EULRING "
        "2016, rated 1268 in Gomocup Freestyle15 (accessed December 8, 2026) "
        "\\cite{gomocupelo}, with 25 games per side. We chose this common "
        "reference after examining both references, so the analysis is exploratory. "
        "Reference engines restart each move with a 200 ms budget; our bots "
        "keep their fixed search budgets.\n"
        "\\begin{align}\n"
        "p_j(R)&=\\frac{1}{1+10^{(R_j-R)/400}},\\\\\n"
        "\\ell(R)&=\\sum_j[S_j\\log p_j+(n_j-S_j)\\log(1-p_j)].\n"
        "\\end{align}\n"
        "Here $S_j=W_j+D_j/2$. We maximize $\\ell$ with a half-game draw prior at "
        "the mean reference rating. Approximate 95\\% Fisher intervals treat the "
        "reference ratings as fixed; all-win or all-loss results receive one-sided "
        "bounds. Repeated openings reduce independence, and these local estimates "
        "may differ from official ratings.\n"
        "\\begin{table}[t]\\centering\\scriptsize\n"
        "\\caption{Gomoku Elo: 50 Games per Player Against EULRING 2016.}"
        "\\label{tab:external-elo}\n\\input{tables/pure_external_elo_rows}\n\\end{table}\n"
        "\\paragraph{Reference sensitivity}"
        "Pure NNUE scores 6/0/44 W/D/L against PELA 2023 (1549). Pooling "
        f"both references gives ${pooled_pure['elo']:.1f}\\pm{pooled_pure['ci95']:.1f}$ "
        f"over 100 games, versus ${external['Pure NNUE']['elo']:.1f}\\pm{external['Pure NNUE']['ci95']:.1f}$ "
        "against EULRING alone. The estimate therefore depends on the reference.\n"
        "\\subsection{Other Rating Scales}\n"
        "Tic-tac-toe uses Bradley--Terry with alpha-beta fixed at 1000. "
        "All 150 games (50 archived AB--MCTS and 100 new Pure games) draw, "
        "giving three equal internal ratings ($\\Delta R=0$).\n"
        "Xiangqi Pure NNUE plays 50 games each against Fairy-Stockfish 14 at "
        "nominal UCI\\_Elo 1500/2000, with 25 per side, one reference thread, "
        "32 MiB hash and 200 ms/move (Table~\\ref{tab:xiangqi-elo}). "
        "This gives a rating relative to those engine levels, rather than a "
        "validated world Xiangqi rating \\cite{fairystockfish}. The three games "
        "use separate rating scales.\n"
        "\\begin{table}[t]\\centering\\footnotesize\n"
        "\\caption{Pure NNUE Against Nominal Fairy-Stockfish Levels.}"
        "\\label{tab:xiangqi-elo}\n\\input{tables/xiangqi_elo_rows}\n\\end{table}\n"
        "\\begin{figure*}[t]\\centering\n"
        "\\includegraphics[width=.95\\textwidth]{elo_other_games}\n"
        "\\caption{Internal Tic-tac-toe and nominal Xiangqi Elo; "
        "the interval is conditional on the reference model.}"
        "\\label{fig:otherelo}\n\\end{figure*}\n"
    )
    (ROOT / "pure_nnue_results.tex").write_text(text, encoding="utf-8")
    protocol = {"new_games": 200, "new_cohorts": 4,
                "calibration_games": 300, "gomoku_calibration_games": 200,
                "primary_gomoku_calibration_games": 150,
                "gomoku_sensitivity_games": 50,
                "xiangqi_calibration_games": 100, "calibration_cohorts": 6,
                "rating_model": "Gomoku: published Freestyle15 anchors; Xiangqi: nominal UCI_Elo references. Anchored score likelihood, half-game draw prior, conditional 95% Fisher intervals. Sweeps: one-sided bound only. TTT: three-player Bradley-Terry, AB=1000, 0.4 virtual draw games per pair.",
                "external_elo": external, "anchors": snapshot,
                "primary_elo_scope": "Same EULRING 2016 opponent, 50 side-balanced games per player; post-hoc exploratory reanalysis",
                "pure_nnue_two_reference_sensitivity": pooled_pure,
                "ttt_internal_elo": ttt_elo, "ttt_rating_games": 150,
                "xiangqi_nominal_elo": xi_elo, "xiangqi_reference": xi_probe,
                "xiangqi_calibration_raw_sha256": xi_data["raw_sha256"],
                "calibration_raw_sha256": calibration["raw_sha256"],
                "gomoku_budget_revision": calibration["metadata"].get("budget_revision"),
                "pure_ttt_verification": str(verification_path.relative_to(ROOT)),
                "pure_ttt_verification_sha256": hashlib.sha256(verification_path.read_bytes()).hexdigest(),
                "baseline": "h_validation_*; hybrid opponents h_neural_pairs_*; Pure opponents p_neural_pairs_*",
                "games": report}
    sources = ["scripts/run_pure_nnue_study.py", "scripts/run_gomocup_study.py",
               "scripts/run_xiangqi_elo_study.py", "scripts/resume_paper_run.py",
               "scripts/render_pure_nnue_results.py", "scripts/evaluate_external_elo.py",
               "src/strategies/minimax.py", "src/strategies/mcts.py",
               "src/neural/cpp_bridge.py", "cpp/engine.cpp", "src/neural/cpp_engine.dll"]
    previous_path = ROOT / "data/pure_nnue_study.json"
    current_hashes = {p: hashlib.sha256((ROOT.parent / p).read_bytes()).hexdigest() for p in sources}
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    protocol["source_sha256"] = previous.get("source_sha256", current_hashes)
    protocol["analysis_sources_sha256"] = current_hashes
    (ROOT / "data/pure_nnue_study.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
