import json
import math
import random
import time

from src.contracts import Decision
from src.games.connect_n import ConnectN
from src.simulation.worker import BotWorker


def play_match(config, index):
    game = ConnectN(**config["game"])
    players = list(config["players"])
    order = [1, 0] if config["swap_sides"] and index % 2 else [0, 1]
    players = [players[i] for i in order]
    seed = config["seed"] + index
    rng, state, history, workers = random.Random(seed), game.initial_state(), [], []
    result, reason, error_message = None, "normal", None
    try:
        for player in players:
            workers.append(BotWorker(game, player))
        while game.outcome(state) is None:
            side = 0 if state.to_move == 1 else 1
            started = time.perf_counter()
            try:
                decision = workers[side].decide(state, game.legal_moves(state), rng.getrandbits(64))
                if not isinstance(decision, Decision) or not isinstance(decision.metrics, dict):
                    raise ValueError("Bot must return Decision with dictionary metrics")
                json.dumps(decision.metrics, allow_nan=False)
                for field in ("nodes", "cutoffs", "depth", "iterations"):
                    value = decision.metrics.get(field)
                    if field in decision.metrics and (type(value) is not int or value < 0):
                        raise ValueError(f"Metric {field} must be a nonnegative integer")
                candidate_list = decision.metrics.get("candidates", [])
                if not isinstance(candidate_list, list):
                    raise ValueError("Metric candidates must be a list")
                for candidate in candidate_list:
                    if not isinstance(candidate, dict):
                        raise ValueError("Each candidate must be an object")
                    game.apply_move(state, candidate.get("move"))
                    score = candidate.get("score")
                    if type(score) not in (int, float) or not math.isfinite(score):
                        raise ValueError("Candidate score must be finite")
                next_state = game.apply_move(state, decision.move)
            except Exception as error:
                result, reason = -state.to_move, "technical_loss"
                error_message = f"{type(error).__name__}: {error}"
                break
            history.append({"move": list(decision.move), "player": state.to_move,
                            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                            "metrics": decision.metrics})
            state = next_state
        if result is None:
            result = game.outcome(state)
    finally:
        for worker in workers:
            worker.close()
    return {"schema_version": 1, "game": config["game"], "seed": seed,
            "players": players, "player_order": order, "moves": history,
            "result": result, "reason": reason, "error": error_message,
            "winning_line": game.winning_line(state), "final_board": state.board}
