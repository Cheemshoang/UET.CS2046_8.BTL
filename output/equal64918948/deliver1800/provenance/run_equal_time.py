"""Run paired, time-limited games and persist each completed game's move log."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations, product
import json
import os
from pathlib import Path
import random
import time

from src.games.registry import create_game
from src.neural.cpp_bridge import get_cpp_lib
from src.strategies.mcts import MCTSAgent
from src.strategies.minimax import MinimaxAgent


ENGINES = ("Alpha-beta", "MCTS", "PVS Heuristic", "Pure NNUE")


def make_agents(game, name):
    candidate_limit = 8 if name == "gomoku" else 16
    pvs = dict(pvs=True, quiescence=True, max_candidates=candidate_limit, use_cpp=True)
    return (
        MinimaxAgent(game, max_candidates=candidate_limit, iterative_deepening=True,
                     use_tt=name == "xiangqi", use_cpp=False),
        MCTSAgent(game, rollout_policy="heuristic", tree_policy="heuristic",
                  max_rollout_steps=4 if name == "gomoku" else 8),
        MinimaxAgent(game, **pvs),
        MinimaxAgent(game, **pvs, eval_mode="pure_nnue",
                     nnue_weights=f"src/neural/weights/pure_rl/nnue_{name}.nnue"),
    )


def play_pair(job):
    name, ms, matchup, opening_id = job
    game = create_game({"name": name})
    agents = make_agents(game, name)
    opening_rng = random.Random(902017 + opening_id)
    start = game.initial_state()
    opening = []
    for ply in range(4):
        legal = list(game.legal_moves(start))
        if name == "gomoku":
            legal = [mv for mv in legal if all(5 <= coord <= 9 for coord in mv)]
        move = opening_rng.choice(legal)
        opening.append(move)
        start = game.apply_move(start, move)
    budget = dict(depth=64, iterations=1_000_000, timeout_seconds=ms / 1000,
                  move_seconds=ms / 1000)
    for order in (matchup, matchup[::-1]):
        rng = random.Random(902017 + opening_id)
        state, moves, reason = start, [], "normal"
        limit = 240 if name == "xiangqi" else 225
        while (outcome := game.outcome(state)) is None:
            if len(moves) + len(opening) >= limit:
                reason, outcome = "ply_limit", 0
                break
            engine = order[0 if state.to_move == 1 else 1]
            started = time.perf_counter()
            decision = agents[engine].select_move(state, game.legal_moves(state), budget, rng)
            elapsed = (time.perf_counter() - started) * 1000
            if engine >= 2 and decision.metrics.get("backend") != "cpp17":
                raise RuntimeError(f"{ENGINES[engine]} failed to use C++")
            moves.append(dict(engine=ENGINES[engine], side=state.to_move, move=decision.move,
                              elapsed_ms=round(elapsed, 3), metrics=decision.metrics))
            state = game.apply_move(state, decision.move)
        yield dict(game=name, budget_ms=ms, opening_id=opening_id, opening=opening,
                   engines=[ENGINES[i] for i in order], matchup=[ENGINES[i] for i in matchup],
                   result=outcome, reason=reason, moves=moves)


def run_pair(job):
    return list(play_pair(job))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[200, 500, 1000])
    parser.add_argument("--max-openings", type=int, default=300)
    parser.add_argument("--start-opening", type=int, default=0)
    args = parser.parse_args()
    if get_cpp_lib() is None:
        raise RuntimeError("Build the native engine before running the benchmark")
    args.output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.seconds
    groups = list(product(("gomoku", "xiangqi"), args.budgets, combinations(range(4), 2)))
    rounds = max(1, args.workers // len(groups))
    with ProcessPoolExecutor(args.workers) as pool, (args.output / "games.jsonl").open("w", encoding="utf-8") as log:
        for start in range(args.start_opening, args.max_openings, rounds):
            if time.monotonic() >= deadline:
                break
            jobs = [(*group, opening) for opening in range(start, min(start + rounds, args.max_openings))
                    for group in groups]
            random.Random(start).shuffle(jobs)
            for count, future in enumerate(as_completed([pool.submit(run_pair, job) for job in jobs]), 1):
                for result in future.result():
                    log.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
                log.flush()
                if count % 20 == 0 or count == len(jobs):
                    print(f"batch={start} pairs={count}/{len(jobs)} remaining={deadline - time.monotonic():.0f}s", flush=True)
            os.fsync(log.fileno())


if __name__ == "__main__":
    main()
