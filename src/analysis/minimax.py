import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import time
import uuid

from src.games.connect_n import ConnectN
from src.strategies.minimax import MinimaxAgent


def compare_minimax(path, output="runs"):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    cases = config.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Comparison requires a nonempty cases list")
    seed = config.get("seed", 42)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    positions = []
    for case in cases:
        game = ConnectN(**case["game"])
        state = game.initial_state()
        for move in case.get("moves", []):
            state = game.apply_move(state, move)
        if game.outcome(state) is not None:
            raise ValueError("Comparison positions must be nonterminal")
        depths = case.get("depths")
        if not isinstance(depths, list) or not depths or any(type(d) is not int or not 1 <= d <= 225 for d in depths):
            raise ValueError("depths must contain integers in [1, 225]")
        MinimaxAgent(game, max_candidates=case.get("max_candidates", 8))
        positions.append((case, game, state))
    directory = Path(output).resolve() / ("minimax-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (directory / "metadata.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform()}, indent=2), encoding="utf-8")
    rows = []
    for index, (case, game, state) in enumerate(positions):
        for depth in case["depths"]:
            expected = None
            for enabled in (False, True):
                bot = MinimaxAgent(game, max_candidates=case.get("max_candidates", 8), alpha_beta=enabled)
                started = time.perf_counter()
                decision = bot.select_move(state, game.legal_moves(state), {"depth": depth}, random.Random(seed))
                think_ms = (time.perf_counter() - started) * 1000
                scores = {tuple(c["move"]): c["score"] for c in decision.metrics["candidates"]}
                if expected is not None and scores != expected:
                    raise RuntimeError("Minimax and alpha-beta scores disagree")
                expected = scores
                rows.append({"case": index, "game": game.name, "to_move": state.to_move,
                             "depth": depth, "alpha_beta": enabled, "score": max(scores.values()),
                             "move": json.dumps(decision.move), "nodes": decision.metrics["nodes"],
                             "cutoffs": decision.metrics["cutoffs"], "think_ms": round(think_ms, 3)})
    with (directory / "comparison.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return directory / "comparison.csv"
