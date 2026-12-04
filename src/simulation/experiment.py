import atexit
import json
import platform
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from src.games.registry import create_game
from src.reporting.export import export_report
from src.simulation.config import expand_config_data, validate_config
from src.simulation.match import play_match
from src.simulation.worker import BotWorker

_POOL_WORKERS: dict[int, list[BotWorker]] = {}


def _cleanup_pool_workers():
    for pair in list(_POOL_WORKERS.values()):
        for w in pair:
            try:
                w.close()
            except Exception:
                pass
    _POOL_WORKERS.clear()


atexit.register(_cleanup_pool_workers)


def _run_match_task(task):
    cfg_idx, match_idx, config = task
    for old_idx in [k for k in _POOL_WORKERS if k != cfg_idx]:
        for w in _POOL_WORKERS.pop(old_idx, ()):
            try:
                w.close()
            except Exception:
                pass
    pair = _POOL_WORKERS.get(cfg_idx)
    if pair is None or any(not w.process.is_alive() for w in pair):
        if pair is not None:
            for w in pair:
                w.close()
        game = create_game(config["game"])
        pair = [BotWorker(game, p) for p in config["players"]]
        _POOL_WORKERS[cfg_idx] = pair

    match = play_match(config, match_idx, worker_pair=pair)
    if match["reason"] != "normal":
        for w in pair:
            w.close()
        _POOL_WORKERS.pop(cfg_idx, None)
    return cfg_idx, match_idx, match


def run_experiment(configs, output="runs", jobs=1):
    if type(jobs) is not int or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    flat_configs = []
    for cfg in configs:
        if isinstance(cfg, list) or (isinstance(cfg, dict) and "sweep" in cfg):
            flat_configs.extend(expand_config_data(cfg))
        else:
            flat_configs.append(validate_config(cfg))
    configs = flat_configs

    created = datetime.now(timezone.utc)
    directory = Path(output).resolve() / f"{created:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "schema_version": 1,
        "created_at": created.isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "jobs": jobs,
        "strategies": sorted({p["strategy"] for config in configs for p in config["players"]}),
    }
    (directory / "config.json").write_text(json.dumps(configs, indent=2, ensure_ascii=False), encoding="utf-8")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    tasks = [
        (cfg_idx, index, config)
        for cfg_idx, config in enumerate(configs)
        for index in range(config["games"])
    ]

    matches = []
    with (directory / "games.jsonl").open("w", encoding="utf-8") as log:
        if jobs == 1 or len(tasks) <= 1:
            for cfg_idx, config in enumerate(configs):
                game = create_game(config["game"])
                worker_pair = [BotWorker(game, p) for p in config["players"]]
                try:
                    for index in range(config["games"]):
                        match = play_match(config, index, worker_pair=worker_pair)
                        if match["reason"] != "normal":
                            for w in worker_pair:
                                w.close()
                            worker_pair = [BotWorker(game, p) for p in config["players"]]
                        matches.append(match)
                        log.write(json.dumps(match, ensure_ascii=False, allow_nan=False) + "\n")
                        log.flush()
                        label = "draw" if match["result"] == 0 else ("X wins" if match["result"] == 1 else "O wins")
                        print(
                            f"{config['game']['name']} #{index + 1}: {label} / {len(match['moves'])} moves / {match['reason']}",
                            flush=True,
                        )
                finally:
                    for w in worker_pair:
                        w.close()
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                for cfg_idx, index, match in pool.map(_run_match_task, tasks):
                    config = configs[cfg_idx]
                    matches.append(match)
                    log.write(json.dumps(match, ensure_ascii=False, allow_nan=False) + "\n")
                    log.flush()
                    label = "draw" if match["result"] == 0 else ("X wins" if match["result"] == 1 else "O wins")
                    print(
                        f"{config['game']['name']} #{index + 1}: {label} / {len(match['moves'])} moves / {match['reason']}",
                        flush=True,
                    )

    export_report(directory, matches, metadata)
    return directory / "report.html"
