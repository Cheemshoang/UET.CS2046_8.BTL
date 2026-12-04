import importlib

from src.games.connect_n import ConnectN


def create_game(game_config: dict):
    if not isinstance(game_config, dict):
        raise ValueError("game config must be a dictionary")
    config = dict(game_config)
    class_path = config.pop("class", None)
    if class_path:
        module_name, sep, cls_name = str(class_path).partition(":")
        if not sep or not module_name or not cls_name:
            raise ValueError("game class must be module:Class")
        cls = getattr(importlib.import_module(module_name), cls_name)
        return cls(**config)

    name = config.get("name")
    if name == "tic_tac_toe":
        config.setdefault("size", 3)
        config.setdefault("connect", 3)
        return ConnectN(**config)
    if name == "gomoku":
        config.setdefault("size", 15)
        config.setdefault("connect", 5)
        return ConnectN(**config)
    if name == "xiangqi":
        from src.games.xiangqi import Xiangqi
        return Xiangqi(**config)
    raise ValueError(f"Supported games: tic_tac_toe (3/3), gomoku (15/5), xiangqi (9x10)")
