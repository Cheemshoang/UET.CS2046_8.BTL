"""Evaluate the four frozen engines against fixed external references."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import random
import time

from scripts.run_equal_time import make_agents, ENGINES
from scripts.evaluate_external_elo import GomocupEngineAgent, FairyStockfishXiangqiAgent
from src.games.registry import create_game
from scripts.evaluate_external_elo import _LineProcess, _send_gomocup_info


class WineGomocupAgent(GomocupEngineAgent):
    def _spawn(self, movetime_ms):
        self.close()
        proc = _LineProcess(self.exe_path)
        proc.send(f'START {self.size}')
        proc.read_until(lambda s: s.strip().upper().startswith('OK'), timeout_sec=60)
        _send_gomocup_info(proc, movetime_ms)
        self._proc = proc
        self._synced_board = None
        return proc


def play(job):
    name, path, rating, engine, opening_id, ms = job
    game = create_game({"name": name})
    state = game.initial_state()
    rng = random.Random(501000 + opening_id)
    opening = []
    for _ in range(4):
        legal = list(game.legal_moves(state))
        if name == "gomoku":
            legal = [m for m in legal if all(5 <= c <= 9 for c in m)]
        move = rng.choice(legal)
        opening.append(move)
        state = game.apply_move(state, move)
    rows = []
    for side in (1, -1):
        current = state
        internal = make_agents(game, name)[engine]
        external = (WineGomocupAgent(game, Path(path), rating, Path(path).name, movetime_ms=ms)
                    if name == "gomoku" else
                    FairyStockfishXiangqiAgent(game, Path(path), rating, movetime_ms=ms))
        moves, reason = [], "normal"
        try:
            while (result := game.outcome(current)) is None:
                if len(moves) + 4 >= (240 if name == "xiangqi" else 225):
                    result, reason = 0, "ply_limit"
                    break
                bot = internal if current.to_move == side else external
                started = time.perf_counter()
                decision = bot.select_move(current, game.legal_moves(current),
                    dict(depth=64, iterations=1000000, timeout_seconds=ms/1000, move_seconds=ms/1000), rng)
                elapsed = (time.perf_counter()-started)*1000
                if decision.metrics.get("fallback"):
                    raise RuntimeError("External engine fallback")
                moves.append(dict(side=current.to_move, move=decision.move, elapsed_ms=elapsed,
                                  internal=current.to_move == side, metrics=decision.metrics))
                current = game.apply_move(current, decision.move)
            rows.append(dict(game=name, anchor=path, anchor_elo=rating, engine=ENGINES[engine],
                opening_id=opening_id, opening=opening, side=side, budget_ms=ms,
                score=(1+result*side)/2, result=result, reason=reason, moves=moves))
        finally:
            external.close()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--pairs", type=int, default=25)
    parser.add_argument("--start-opening", type=int, default=0)
    parser.add_argument("--movetime-ms", type=int, default=200)
    parser.add_argument("--game", choices=("gomoku", "xiangqi"))
    args = parser.parse_args()
    anchors = json.loads(args.config.read_text())
    if args.game:
        anchors = [anchor for anchor in anchors if anchor["game"] == args.game]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"protocol.json").write_text(json.dumps(dict(anchors=anchors, pairs=args.pairs,
        workers=args.workers, movetime_ms=args.movetime_ms, checkpoint_gomoku="7.5h", checkpoint_xiangqi="8.5h"), indent=2))
    jobs = [(a["game"], a["path"], a["rating"], engine, opening, args.movetime_ms)
            for opening in range(args.start_opening, args.start_opening + args.pairs)
            for a in anchors for engine in range(4)]
    with ProcessPoolExecutor(args.workers) as pool, (args.output/"games.jsonl").open("w") as file:
        futures = {pool.submit(play, job): job for job in jobs}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                rows = future.result()
                for row in rows:
                    file.write(json.dumps(row, allow_nan=False)+"\n")
                file.flush()
                print(f"pairs={count}/{len(jobs)}", flush=True)
            except Exception as error:
                with (args.output/"errors.jsonl").open("a") as errors:
                    errors.write(json.dumps(dict(job=futures[future], error=repr(error)))+"\n")
                print(f"ERROR {futures[future]} {error}", flush=True)


if __name__ == "__main__":
    main()
