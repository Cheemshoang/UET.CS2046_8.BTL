"""Run separately from unit tests: python -m src.analysis.benchmark_rollout."""
import json
import random
import statistics
import time

from src.games.connect_n import ConnectN
from src.strategies.mcts import MCTSAgent


class ReferenceMCTS(MCTSAgent):
    def _rollout(self, state, rng):
        result = self.game.outcome(state)
        if result is not None:
            return result
        moves = self.game.legal_moves(state)
        rng.shuffle(moves)
        for move in moves:
            state = self.game.apply_move(state, move)
            result = self.game.outcome(state)
            if result is not None:
                return result
        raise RuntimeError("Reference rollout did not terminate")


def benchmark_rollout(iterations=1000):
    game = ConnectN("gomoku", 15, 5)
    initial = game.initial_state()
    middle = initial
    for move in ((7, 7), (7, 8), (8, 7), (6, 7), (8, 8), (6, 8)):
        middle = game.apply_move(middle, move)
    rows = []
    for label, state in (("empty", initial), ("six_moves", middle)):
        samples = {"reference": [], "fast": []}
        for repeat in range(3):
            decisions = []
            # Alternate timing order to reduce a consistent warm-up bias.
            modes = (("reference", ReferenceMCTS), ("fast", MCTSAgent))
            if repeat % 2:
                modes = modes[::-1]
            for name, cls in modes:
                started = time.perf_counter()
                decision = cls(game).select_move(state, game.legal_moves(state), {"iterations": iterations}, random.Random(42 + repeat))
                samples[name].append(time.perf_counter() - started)
                decisions.append(decision)
            assert decisions[0] == decisions[1], "Rollout optimization changed search decisions or metrics"
        reference, fast = (statistics.median(samples[name]) for name in ("reference", "fast"))
        rows.append({"position": label, "iterations": iterations, "samples_seconds": samples,
                     "reference_median_seconds": reference, "fast_median_seconds": fast,
                     "reduction_percent": 100 * (1 - fast / reference)})
    return rows


if __name__ == "__main__":
    rows = benchmark_rollout()
    print(json.dumps(rows, indent=2))
    if any(row["reduction_percent"] < 20 for row in rows):
        raise SystemExit("Rollout optimization did not meet the 20% median target")
