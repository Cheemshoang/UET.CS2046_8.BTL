import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.reporting.export import export_report
from src.simulation.config import validate_config
from src.simulation.match import play_match


def run_experiment(configs, output="runs"):
    configs = [validate_config(config) for config in configs]
    created = datetime.now(timezone.utc)
    directory = Path(output).resolve() / f"{created:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {"schema_version": 1, "created_at": created.isoformat(),
                "python": platform.python_version(), "platform": platform.platform(),
                "strategies": sorted({p["strategy"] for config in configs for p in config["players"]})}
    (directory / "config.json").write_text(json.dumps(configs, indent=2, ensure_ascii=False), encoding="utf-8")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    matches = []
    with (directory / "games.jsonl").open("w", encoding="utf-8") as log:
        for config in configs:
            for index in range(config["games"]):
                match = play_match(config, index)
                matches.append(match)
                log.write(json.dumps(match, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                label = "draw" if match["result"] == 0 else ("X wins" if match["result"] == 1 else "O wins")
                print(f"{config['game']['name']} #{index + 1}: {label} / {len(match['moves'])} moves / {match['reason']}", flush=True)
    export_report(directory, matches, metadata)
    return directory / "report.html"
