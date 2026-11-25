import csv
import json
import re
from importlib.resources import files


MATCH_COLUMNS = ["game", "seed", "player_x", "player_o", "winner", "reason", "moves", "elapsed_ms", "nodes", "think_ms", "startup_black_ms", "startup_white_ms"]


def match_row(match):
    return [match["game"]["name"], match["seed"], match["players"][0]["name"],
            match["players"][1]["name"], match["result"], match["reason"], len(match["moves"]),
            round(sum(m["elapsed_ms"] for m in match["moves"]), 3),
            sum(m["metrics"].get("nodes", 0) for m in match["moves"]),
            round(sum(m.get("think_ms", m["elapsed_ms"]) for m in match["moves"]), 3),
            *match.get("worker_startup_ms", [None, None])]


def export_report(directory, matches, metadata, analysis_html="", write_csv=True):
    assets = files("src.reporting").joinpath("assets")
    payload = json.dumps({"matches": matches, "metadata": metadata}, ensure_ascii=False, allow_nan=False)
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    page = assets.joinpath("template.html").read_text(encoding="utf-8")
    replacements = {
        "/* REPORT_CSS */": assets.joinpath("styles.css").read_text(encoding="utf-8"),
        "/* REPORT_JS */": assets.joinpath("viewer.js").read_text(encoding="utf-8"),
        "/* REPORT_DATA */": payload,
        "<!-- ANALYSIS_REPORT -->": analysis_html,
    }
    page = re.sub(r"/\* REPORT_(?:CSS|JS|DATA) \*/|<!-- ANALYSIS_REPORT -->",
                  lambda match: replacements[match[0]], page)
    (directory / "report.html").write_text(page, encoding="utf-8")
    if not write_csv:
        return
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(MATCH_COLUMNS)
        for match in matches:
            writer.writerow(match_row(match))
