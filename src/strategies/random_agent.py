from src.contracts import Decision


class RandomAgent:
    def __init__(self, game):
        self.game = game

    def select_move(self, state, legal_moves, budget, rng):
        if not legal_moves or self.game.outcome(state) is not None:
            raise ValueError("RandomAgent requires a nonterminal state with legal moves")
        move = rng.choice(legal_moves)
        return Decision(
            move=move,
            metrics={
                "nodes": 1,
                "candidates": [{"move": move, "score": 0.0}],
            },
        )
