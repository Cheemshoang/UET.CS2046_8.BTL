import csv
import json
import re
from importlib.resources import files


CSV_COLUMNS = [
    "game",
    "seed",
    "player_x",
    "player_o",
    "x_strategy",
    "o_strategy",
    "x_c",
    "o_c",
    "x_uct_variant",
    "o_uct_variant",
    "x_rollout",
    "o_rollout",
    "x_iterations",
    "o_iterations",
    "x_depth",
    "o_depth",
    "x_alpha_beta",
    "o_alpha_beta",
    "x_pvs",
    "o_pvs",
    "x_eval_mode",
    "o_eval_mode",
    "winner",
    "reason",
    "moves",
    "elapsed_ms",
    "think_ms",
    "nodes",
    "x_nodes",
    "o_nodes",
    "x_cutoffs",
    "o_cutoffs",
]


def _player_field(player: dict, section: str, key: str, default=""):
    if not isinstance(player, dict):
        return default
    sub = player.get(section, {})
    if not isinstance(sub, dict):
        return default
    val = sub.get(key, default)
    return default if val is None else val


def export_report(directory, matches, metadata):
    assets = files("src.reporting").joinpath("assets")
    payload = json.dumps({"matches": matches, "metadata": metadata}, ensure_ascii=False, allow_nan=False)
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    page = assets.joinpath("template.html").read_text(encoding="utf-8")
    replacements = {
        "/* REPORT_CSS */": assets.joinpath("styles.css").read_text(encoding="utf-8"),
        "/* REPORT_JS */": assets.joinpath("viewer.js").read_text(encoding="utf-8"),
        "/* REPORT_DATA */": payload,
    }
    page = re.sub(
        r"/\* REPORT_(?:CSS|JS|DATA) \*/",
        lambda match: replacements[match[0]],
        page,
    )
    (directory / "report.html").write_text(page, encoding="utf-8")
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(CSV_COLUMNS)
        for match in matches:
            px = match["players"][0] if len(match.get("players", [])) > 0 else {}
            po = match["players"][1] if len(match.get("players", [])) > 1 else {}
            moves = match.get("moves", [])
            x_moves = [m for m in moves if m.get("player") == 1]
            o_moves = [m for m in moves if m.get("player") == -1]

            x_strat = px.get("strategy", "")
            o_strat = po.get("strategy", "")
            x_is_mcts = x_strat.endswith(":MCTSAgent")
            o_is_mcts = o_strat.endswith(":MCTSAgent")
            x_is_mm = x_strat.endswith(":MinimaxAgent")
            o_is_mm = o_strat.endswith(":MinimaxAgent")

            elapsed_total = round(sum(m.get("elapsed_ms", 0.0) for m in moves), 3)
            think_total = round(sum(m.get("think_ms", m.get("elapsed_ms", 0.0)) for m in moves), 3)
            x_nodes = sum(m.get("metrics", {}).get("nodes", 0) for m in x_moves)
            o_nodes = sum(m.get("metrics", {}).get("nodes", 0) for m in o_moves)
            x_cutoffs = sum(m.get("metrics", {}).get("cutoffs", 0) for m in x_moves)
            o_cutoffs = sum(m.get("metrics", {}).get("cutoffs", 0) for m in o_moves)

            writer.writerow([
                match["game"]["name"],
                match["seed"],
                px.get("name", ""),
                po.get("name", ""),
                x_strat,
                o_strat,
                _player_field(px, "params", "c", 1.4142 if x_is_mcts else ""),
                _player_field(po, "params", "c", 1.4142 if o_is_mcts else ""),
                _player_field(px, "params", "uct_variant", "standard" if x_is_mcts else ""),
                _player_field(po, "params", "uct_variant", "standard" if o_is_mcts else ""),
                _player_field(px, "params", "rollout_policy", "random" if x_is_mcts else ""),
                _player_field(po, "params", "rollout_policy", "random" if o_is_mcts else ""),
                _player_field(px, "budget", "iterations", 1000 if x_is_mcts else ""),
                _player_field(po, "budget", "iterations", 1000 if o_is_mcts else ""),
                _player_field(px, "budget", "depth", "" if not x_is_mm else _player_field(px, "budget", "depth", 2)),
                _player_field(po, "budget", "depth", "" if not o_is_mm else _player_field(po, "budget", "depth", 2)),
                _player_field(px, "params", "alpha_beta", True if x_is_mm else ""),
                _player_field(po, "params", "alpha_beta", True if o_is_mm else ""),
                _player_field(px, "params", "pvs", False if x_is_mm else ""),
                _player_field(po, "params", "pvs", False if o_is_mm else ""),
                _player_field(px, "params", "eval_mode", "heuristic" if x_is_mm else ""),
                _player_field(po, "params", "eval_mode", "heuristic" if o_is_mm else ""),
                match["result"],
                match["reason"],
                len(moves),
                elapsed_total,
                think_total,
                x_nodes + o_nodes,
                x_nodes,
                o_nodes,
                x_cutoffs,
                o_cutoffs,
            ])
