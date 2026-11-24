import copy
import importlib
import json
import math

from src.games.connect_n import ConnectN

STRATEGY = "src.strategies.minimax:MinimaxAgent"


def default_config(name, opponent="minimax"):
    if opponent not in ("minimax", "mcts"):
        raise ValueError("opponent must be minimax or mcts")
    small = name == "tic_tac_toe"
    config = {
        "game": {"name": name, "size": 3 if small else 15, "connect": 3 if small else 5},
        "players": [{"name": f"Minimax {label}", "strategy": STRATEGY,
                     "params": {"max_candidates": 8},
                     "budget": {"depth": 9 if small else 2, "timeout_seconds": 10}}
                    for label in ("A", "B")],
        "seed": 42, "games": 2, "swap_sides": True,
    }
    if opponent == "mcts":
        config["players"][1] = {
            "name": "MCTS + UCT", "strategy": "src.strategies.mcts:MCTSAgent",
            "params": {"c": 1.4},
            "budget": {"iterations": 1000 if small else 300, "timeout_seconds": 10},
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
    ConnectN(**config["game"])
    if type(config.get("games")) is not int or not 1 <= config["games"] <= 10_000:
        raise ValueError("games must be an integer in [1, 10000]")
    if type(config.get("seed")) is not int:
        raise ValueError("seed must be an integer")
    if type(config.get("swap_sides")) is not bool:
        raise ValueError("swap_sides must be boolean")
    players = config.get("players")
    if not isinstance(players, list) or len(players) != 2:
        raise ValueError("Exactly two players are required")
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
        depth = budget.get("depth", 9 if config["game"]["size"] == 3 else 2)
        if type(depth) is not int or not 1 <= depth <= 225:
            raise ValueError("depth must be an integer in [1, 225]")
        iterations = budget.get("iterations", 1000)
        if type(iterations) is not int or not 1 <= iterations <= 1_000_000:
            raise ValueError("iterations must be an integer in [1, 1000000]")
    return config


def load_config(path):
    with open(path, encoding="utf-8-sig") as source:
        return validate_config(json.load(source))
