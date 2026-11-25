import csv
import html
import importlib.util


def require_analysis():
    if importlib.util.find_spec("matplotlib") is None:
        raise ValueError("Sweep figures require the analysis extra: uv sync --extra analysis")


def new_summary(config, configuration):
    return [{"configuration": configuration, "game": config["game"]["name"], "player_index": index,
             "name": player["name"], "strategy": player["strategy"],
             "c": player.get("params", {}).get("c"),
             "iterations": player.get("budget", {}).get("iterations"),
             "rollout": player.get("params", {}).get("rollout", "random") if player["strategy"].endswith(":MCTSAgent") else "",
             "games": 0, "normal_games": 0, "wins": 0, "draws": 0, "losses": 0,
             "error_games": 0, "technical_wins": 0, "technical_losses": 0,
             "moves": 0, "think_ms": 0.0, "nodes": 0}
            for index, player in enumerate(config["players"])]


def record_result(rows, match):
    for row in rows:
        side = 1 if match["player_order"].index(row["player_index"]) == 0 else -1
        row["games"] += 1
        won = match["result"] == side
        if match["reason"] == "normal":
            row["normal_games"] += 1
            row["draws" if match["result"] == 0 else "wins" if won else "losses"] += 1
        else:
            row["error_games"] += 1
            row["technical_wins" if won else "technical_losses"] += 1
        moves = [move for move in match["moves"] if move["player"] == side]
        row["moves"] += len(moves)
        row["think_ms"] += sum(move.get("think_ms", move["elapsed_ms"]) for move in moves)
        row["nodes"] += sum(move["metrics"].get("nodes", 0) for move in moves)


def finish_summary(rows):
    for row in rows:
        normal = row["normal_games"]
        row["win_rate"] = row["wins"] / normal if normal else None
        row["draw_rate"] = row["draws"] / normal if normal else None
        row["loss_rate"] = row["losses"] / normal if normal else None
        row["mean_think_ms"] = row["think_ms"] / row["moves"] if row["moves"] else None
        row["mean_nodes"] = row["nodes"] / row["moves"] if row["moves"] else None


def export_analysis(directory, rows, player_index):
    require_analysis()
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    finish_summary(rows)
    with (directory / "sweep-summary.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figures = directory / "figures"
    figures.mkdir()
    selected = [row for row in rows if row["player_index"] == player_index]
    images = []
    for game, rollout in sorted({(row["game"], row["rollout"]) for row in selected}):
        subset = [row for row in selected if (row["game"], row["rollout"]) == (game, rollout)]
        figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
        try:
            for c in sorted({row["c"] for row in subset}):
                curve = sorted([row for row in subset if row["c"] == c], key=lambda row: row["iterations"])
                axis.plot([row["iterations"] for row in curve],
                          [float("nan") if row["win_rate"] is None else row["win_rate"] for row in curve],
                          marker="o", label=f"c={c:g}")
            axis.set(xlabel="MCTS iterations per move", ylabel="Win rate (normal games only)",
                     ylim=(-0.03, 1.03), title=f"{game} / {rollout} rollout")
            iterations = sorted({row["iterations"] for row in subset})
            axis.set_xticks(iterations)
            axis.set_xlim(0, iterations[-1] * 1.05)
            if any(row["win_rate"] is None for row in subset):
                axis.text(0.02, 0.97, "Missing points: no normal completed games.",
                          transform=axis.transAxes, va="top", fontsize=8)
            axis.grid(alpha=0.25)
            axis.legend()
            stem = f"{game}-{rollout}-win-rate"
            figure.savefig(figures / f"{stem}.png", dpi=180)
            figure.savefig(figures / f"{stem}.svg")
            svg = (figures / f"{stem}.svg").read_text(encoding="utf-8")
            images.append(svg[svg.index("<svg"):])
        finally:
            plt.close(figure)
    columns = ("configuration", "name", "c", "iterations", "rollout", "games", "wins", "draws", "losses", "error_games", "win_rate", "mean_think_ms")
    def value(cell):
        if cell is None:
            return "—"
        return f"{cell:.4g}" if isinstance(cell, float) else str(cell)
    table = "<thead><tr>" + "".join(f"<th>{html.escape(key)}</th>" for key in columns) + "</tr></thead><tbody>"
    for row in rows:
        table += "<tr>" + "".join(f"<td>{html.escape(value(row[key]))}</td>" for key in columns) + "</tr>"
    table += "</tbody>"
    return ('<section class="analysis-report"><h2>Experiment results</h2>'
            '<p>Rates exclude technical losses and technical wins. Error games are reported separately. '
            'A missing rate means there were no normal completed games. Replay selection may be sampled; '
            'CSV and charts include every completed match.</p><div class="analysis-figures">'
            + "".join(images) + '</div><div class="analysis-table"><table>' + table + '</table></div></section>')
