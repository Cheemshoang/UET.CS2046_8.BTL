import copy
import itertools
import json
import math
from pathlib import Path

from src.simulation.config import load_config, validate_config


def load_sweep(path, pilot=False):
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(spec, dict):
        raise ValueError("Sweep must be a JSON object")
    base_path = spec["base_config"]
    if not isinstance(base_path, str):
        raise ValueError("base_config must be a path")
    base = load_config(path.parent / base_path)
    player = spec["player"]
    if type(player) is not int or player not in (0, 1):
        raise ValueError("player must be 0 or 1")
    if base["players"][player]["strategy"] != "src.strategies.mcts:MCTSAgent":
        raise ValueError("Sweep player must use MCTSAgent")
    games = spec.get("games", 50)
    if type(games) is not int or not 2 <= games <= 10_000 or games % 2:
        raise ValueError("Sweep games must be an even integer in [2, 10000]")
    cs, iterations, rollouts = spec["c"], spec["iterations"], spec["rollouts"]
    if not isinstance(cs, list) or not cs or any(type(c) not in (int, float) or not math.isfinite(c) or c < 0 for c in cs):
        raise ValueError("c must be a nonempty list of finite nonnegative numbers")
    if not isinstance(iterations, list) or not iterations or any(type(n) is not int or not 1 <= n <= 1_000_000 for n in iterations):
        raise ValueError("iterations must be a nonempty list of positive integers up to 1000000")
    if not isinstance(rollouts, list) or not rollouts or any(r not in ("random", "heuristic") for r in rollouts):
        raise ValueError("rollouts must contain random or heuristic")
    if any(len(values) != len(set(values)) for values in (cs, iterations, rollouts)):
        raise ValueError("Sweep axes must not contain duplicates")
    configs = []
    for c, count, rollout in itertools.product(cs, iterations, rollouts):
        config = copy.deepcopy(base)
        config["games"] = 2 if pilot else games
        config["swap_sides"] = True
        config["players"][player].setdefault("params", {}).update(c=c, rollout=rollout)
        config["players"][player].setdefault("budget", {})["iterations"] = count
        configs.append(validate_config(config))
    return configs, player


def run_sweep(path, output="runs", pilot=False):
    from src.simulation.experiment import run_experiment
    configs, player = load_sweep(path)
    full_games = configs[0]["games"] if pilot else None
    if pilot:
        for config in configs:
            config["games"] = 2
    return run_experiment(configs, output, sweep_player=player, pilot_full_games=full_games)
