import copy
import importlib
import json
import math

from src.games.registry import create_game

STRATEGY = "src.strategies.minimax:MinimaxAgent"


def default_config(name, opponent="minimax"):
    if opponent not in ("minimax", "mcts", "random", "pvs_nnue", "gumbel_resnet"):
        raise ValueError("opponent must be minimax, mcts, random, pvs_nnue, or gumbel_resnet")
    if name == "tic_tac_toe":
        game_cfg = {"name": "tic_tac_toe", "size": 3, "connect": 3}
        default_depth, default_iters, max_cand = 9, 1000, 8
    elif name == "gomoku":
        game_cfg = {"name": "gomoku", "size": 15, "connect": 5}
        default_depth, default_iters, max_cand = 2, 300, 8
    elif name == "xiangqi":
        game_cfg = {"name": "xiangqi"}
        default_depth, default_iters, max_cand = 2, 200, 16
    else:
        raise ValueError(f"Unsupported default game: {name}")

    config = {
        "game": game_cfg,
        "players": [{"name": f"Minimax {label}", "strategy": STRATEGY,
                     "params": {"max_candidates": max_cand},
                     "budget": {"depth": default_depth, "timeout_seconds": 10}}
                    for label in ("A", "B")],
        "seed": 42, "games": 2, "swap_sides": True,
    }
    if opponent == "mcts":
        config["players"][1] = {
            "name": "MCTS + UCT", "strategy": "src.strategies.mcts:MCTSAgent",
            "params": {"c": 1.4},
            "budget": {"iterations": default_iters, "timeout_seconds": 10},
        }
    elif opponent == "random":
        config["players"][1] = {
            "name": "Random", "strategy": "src.strategies.random_agent:RandomAgent",
            "params": {},
            "budget": {"timeout_seconds": 10},
        }
    elif opponent == "pvs_nnue":
        config["players"][1] = {
            "name": "PVS + NNUE (C++ SOTA)", "strategy": STRATEGY,
            "params": {"max_candidates": max_cand, "alpha_beta": True, "pvs": True, "quiescence": True, "eval_mode": "nnue"},
            "budget": {"depth": 9 if name == "tic_tac_toe" else 4, "timeout_seconds": 10},
        }
    elif opponent == "gumbel_resnet":
        config["players"][1] = {
            "name": "Gumbel AlphaZero ResNet", "strategy": "src.strategies.mcts:MCTSAgent",
            "params": {"c": 1.5, "uct_variant": "gumbel", "rollout_policy": "resnet"},
            "budget": {"iterations": 64, "timeout_seconds": 10},
        }
    return config


def strategy_class(path):
    module, separator, name = path.partition(":")
    if not separator or not module or not name:
        raise ValueError("strategy must be module:Class")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory) or not callable(getattr(factory, "select_move", None)):
        raise ValueError("strategy class must implement select_move")
    return factory


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object")
    config = copy.deepcopy(config)
    if "game" not in config or not isinstance(config["game"], dict):
        raise ValueError("game configuration must be an object")
    game = create_game(config["game"])
    if type(config.get("games")) is not int or not 1 <= config["games"] <= 10_000:
        raise ValueError("games must be an integer in [1, 10000]")
    if type(config.get("seed")) is not int:
        raise ValueError("seed must be an integer")
    if type(config.get("swap_sides")) is not bool:
        raise ValueError("swap_sides must be boolean")
    players = config.get("players")
    if not isinstance(players, list) or len(players) != 2:
        raise ValueError("Exactly two players are required")
    default_depth = 9 if getattr(game, "size", None) == 3 else 2
    for player in players:
        if not isinstance(player, dict) or not isinstance(player.get("name"), str) or not player["name"].strip():
            raise ValueError("Each player needs a nonempty name")
        if not isinstance(player.get("strategy"), str):
            raise ValueError("Each player needs a strategy import path")
        strategy_class(player["strategy"])
        if not isinstance(player.get("params", {}), dict):
            raise ValueError("params must be an object")
        budget = player.get("budget", {})
        if not isinstance(budget, dict):
            raise ValueError("budget must be an object")
        seconds = budget.get("timeout_seconds", 10)
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 3600:
            raise ValueError("timeout_seconds must be finite, in (0, 3600]")
        depth = budget.get("depth", default_depth)
        if type(depth) is not int or not 1 <= depth <= 225:
            raise ValueError("depth must be an integer in [1, 225]")
        iterations = budget.get("iterations", 1000)
        if type(iterations) is not int or not 1 <= iterations <= 1_000_000:
            raise ValueError("iterations must be an integer in [1, 1000000]")
    return config


def _set_nested(target: dict, dotted_key: str, value):
    parts = dotted_key.split(".")
    cur = target
    for part in parts[:-1]:
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = cur.setdefault(part, {})
    last = parts[-1]
    if last.isdigit():
        cur[int(last)] = value
    else:
        cur[last] = value


def expand_config_data(raw) -> list[dict]:
    if isinstance(raw, list):
        expanded = []
        for item in raw:
            expanded.extend(expand_config_data(item))
        return expanded
    if not isinstance(raw, dict):
        raise ValueError("Config must be a JSON object or list of objects")
    if "sweep" not in raw:
        return [validate_config(raw)]
    base = copy.deepcopy(raw)
    sweep_spec = base.pop("sweep")
    if not isinstance(sweep_spec, dict) or not sweep_spec:
        raise ValueError("sweep must be a nonempty object mapping parameter paths to lists")
    import itertools
    keys = list(sweep_spec.keys())
    value_lists = []
    for k in keys:
        vals = sweep_spec[k]
        if not isinstance(vals, list) or not vals:
            raise ValueError(f"sweep[{k!r}] must be a nonempty list")
        value_lists.append(vals)
    configs = []
    for combo in itertools.product(*value_lists):
        item = copy.deepcopy(base)
        player_suffixes = {0: [], 1: []}
        for raw_key, v in zip(keys, combo):
            for k in (part.strip() for part in raw_key.split(",") if part.strip()):
                _set_nested(item, k, v)
                short_k = k.split(".")[-1]
                if k.startswith("players.0."):
                    player_suffixes[0].append(f"{short_k}={v}")
                elif k.startswith("players.1."):
                    player_suffixes[1].append(f"{short_k}={v}")
        for p_idx in (0, 1):
            if player_suffixes[p_idx] and isinstance(item.get("players"), list) and len(item["players"]) > p_idx:
                base_name = item["players"][p_idx].get("name", f"Player {p_idx + 1}")
                suffix_str = ", ".join(player_suffixes[p_idx])
                item["players"][p_idx]["name"] = f"{base_name} ({suffix_str})"
        configs.append(validate_config(item))
    return configs


def load_config(path):
    with open(path, encoding="utf-8-sig") as source:
        data = json.load(source)
    if isinstance(data, dict) and "sweep" not in data:
        return validate_config(data)
    expanded = expand_config_data(data)
    return expanded[0] if len(expanded) == 1 else expanded


def load_configs(path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as source:
        data = json.load(source)
    return expand_config_data(data)
