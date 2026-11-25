import json
import csv
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.reporting.export import MATCH_COLUMNS, export_report, match_row
from src.simulation.config import validate_config
from src.simulation.match import play_match


def run_experiment(configs, output="runs", *, sweep_player=None, pilot_full_games=None):
    configs = [validate_config(config) for config in configs]
    if sweep_player is not None:
        from src.analysis.results import export_analysis, new_summary, record_result, require_analysis
        require_analysis()
    started = time.perf_counter()
    created = datetime.now(timezone.utc)
    directory = Path(output).resolve() / f"{created:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {"schema_version": 1, "created_at": created.isoformat(),
                "python": platform.python_version(), "platform": platform.platform(),
                "strategies": sorted({p["strategy"] for config in configs for p in config["players"]})}
    (directory / "config.json").write_text(json.dumps(configs, indent=2, ensure_ascii=False), encoding="utf-8")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    matches, summaries, totals = [], [], {}
    with (directory / "games.jsonl").open("w", encoding="utf-8") as log, (directory / "summary.csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["configuration", *MATCH_COLUMNS] if sweep_player is not None else MATCH_COLUMNS)
        for configuration, config in enumerate(configs):
            rows = new_summary(config, configuration) if sweep_player is not None else None
            total = totals.setdefault(config["game"]["name"], {"games": 0, "normal_wins": 0, "draws": 0, "errors": 0})
            for index in range(config["games"]):
                match = play_match(config, index)
                if sweep_player is not None:
                    match["configuration"] = configuration
                    record_result(rows, match)
                if sweep_player is None or index < 2:
                    matches.append(match)
                log.write(json.dumps(match, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                writer.writerow([configuration, *match_row(match)] if sweep_player is not None else match_row(match))
                csv_file.flush()
                total["games"] += 1
                total["errors" if match["reason"] != "normal" else "draws" if match["result"] == 0 else "normal_wins"] += 1
                label = "draw" if match["result"] == 0 else ("Black wins" if match["result"] == 1 else "White wins")
                print(f"{config['game']['name']} config {configuration + 1}/{len(configs)} #{index + 1}: {label} / {len(match['moves'])} moves / {match['reason']}", flush=True)
            if rows is not None:
                summaries.extend(rows)
    metadata.update(wall_seconds=time.perf_counter() - started, game_totals=totals)
    analysis_html = ""
    if sweep_player is not None:
        metadata.update(sweep_player=sweep_player, pilot=pilot_full_games is not None, configurations=len(configs),
                        total_games=sum(c["games"] for c in configs), replay_sampled=any(c["games"] > 2 for c in configs))
        analysis_html = export_analysis(directory, summaries, sweep_player)
        if pilot_full_games is not None:
            metadata["full_games_per_configuration"] = pilot_full_games
            metadata["estimated_full_seconds"] = metadata["wall_seconds"] * pilot_full_games / 2
            print(f"Pilot wall time: {metadata['wall_seconds']:.1f}s; estimate at {pilot_full_games} games/config: {metadata['estimated_full_seconds']:.1f}s (same budgets/machine; includes observed faults/timeouts)")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    export_report(directory, matches, metadata, analysis_html, write_csv=False)
    return directory / "report.html"
