from src.contracts import Decision
from src.games.evaluation import candidates, evaluate

WIN = 1_000_000_000


class MinimaxAgent:
    def __init__(self, game, max_candidates=8, alpha_beta=True):
        if type(alpha_beta) is not bool:
            raise ValueError("alpha_beta must be boolean")
        if type(max_candidates) is not int or not 1 <= max_candidates <= 225:
            raise ValueError("max_candidates must be an integer in [1, 225]")
        self.game = game
        self.max_candidates = max_candidates
        self.alpha_beta = alpha_beta

    def select_move(self, state, legal_moves, budget, rng):
        game = self.game
        depth = min(budget.get("depth", 9 if game.size == 3 else 2), len(legal_moves))
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        nodes, cutoffs = 0, 0

        def moves(position):
            if game.size == 3:
                return game.legal_moves(position)
            return candidates(game, position, self.max_candidates)

        def search(position, remaining, alpha, beta):
            nonlocal nodes, cutoffs
            nodes += 1
            result = game.outcome(position)
            if result is not None:
                return 0 if result == 0 else result * position.to_move * (WIN + remaining)
            if remaining == 0:
                return evaluate(game, position)
            best = -float("inf")
            for move in moves(position):
                value = -search(game.apply_move(position, move), remaining - 1, -beta, -alpha)
                best = max(best, value)
                alpha = max(alpha, value)
                if self.alpha_beta and alpha >= beta:
                    cutoffs += 1
                    break
            return best

        scored = []
        for move in moves(state):
            # Full root windows keep tied scores exact for seeded tie-breaking.
            value = -search(game.apply_move(state, move), depth - 1, -float("inf"), float("inf"))
            scored.append((value, move))
        best = max(value for value, _ in scored)
        move = rng.choice([move for value, move in scored if value == best])
        return Decision(move, {
            "nodes": nodes, "cutoffs": cutoffs, "depth": depth,
            "alpha_beta": self.alpha_beta,
            "candidate_limit": None if game.size == 3 else self.max_candidates,
            "candidates": [{"move": m, "score": v} for v, m in scored],
        })
