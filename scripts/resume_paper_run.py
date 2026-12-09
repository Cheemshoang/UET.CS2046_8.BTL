"""Continue an interrupted paper run, preserving its validated prefix of games."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from scripts.summarize_paper_run import summarize
from src.reporting.export import export_report
from src.simulation.config import validate_config
from src.simulation.experiment import _run_match_task


def remaining_tasks(configs, matches):
    tasks = [(i, j, c) for i, c in enumerate(configs) for j in range(c["games"])]
    if len(matches) > len(tasks):
        raise ValueError("More logged games than scheduled")
    for match, (i, j, config) in zip(matches, tasks):
        order = [1, 0] if config["swap_sides"] and j % 2 else [0, 1]
        if (match["seed"] != config["seed"]+j or match["game"] != config["game"]
                or match["player_order"] != order
                or match["players"] != [config["players"][k] for k in order]
                or match["reason"] != "normal"):
            raise ValueError("Saved games do not match a successful scheduled prefix")
    return tasks[len(matches):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset")
    args = parser.parse_args()
    run = args.run.resolve()
    configs = [validate_config(c) for c in json.loads((run / "config.json").read_text())]
    raw = run / "games.jsonl"
    matches = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    tasks = remaining_tasks(configs, matches)
    cursor = 0
    for config in configs:
        count = min(config["games"], max(0, len(matches)-cursor))
        if count == config["games"]:
            summarize(config, matches[cursor:cursor+count])
        cursor += config["games"]
    metadata = json.loads((run / "metadata.json").read_text())
    metadata.setdefault("resumptions", []).append({"at": datetime.now(timezone.utc).isoformat(),
                                                   "preserved_games": len(matches), "remaining_games": len(tasks)})
    (run / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Resuming {args.dataset}: {len(matches)} preserved, {len(tasks)} remaining", flush=True)
    with raw.open("a", encoding="utf-8") as log, ProcessPoolExecutor(max_workers=4) as pool:
        for i, j, match in pool.map(_run_match_task, tasks):
            log.write(json.dumps(match, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            matches.append(match)
            print(f"{args.dataset} {len(matches)}: {match['reason']} / {len(match['moves'])} moves", flush=True)
    export_report(run, matches, metadata)
    subprocess.run([sys.executable, "-m", "scripts.summarize_paper_run", str(run), args.dataset], check=True)


if __name__ == "__main__":
    main()
