import math
from dataclasses import dataclass, field

from src.contracts import Decision, Move, State


def uct_score(wins, visits, parent_visits, c):
    if visits == 0:
        return math.inf
    return wins / visits + c * math.sqrt(math.log(parent_visits) / visits)


@dataclass
class _Node:
    state: State
    player: int
    untried: list[Move]
    children: dict[Move, "_Node"] = field(default_factory=dict)
    visits: int = 0
    wins: float = 0.0

    def record(self, outcome):
        self.visits += 1
        # Each child stores reward for the player who chose its incoming move.
        self.wins += 0.5 if outcome == 0 else float(outcome == self.player)


class MCTSAgent:
    def __init__(self, game, c=math.sqrt(2)):
        if type(c) not in (int, float) or not math.isfinite(c) or c < 0:
            raise ValueError("c must be a finite nonnegative number")
        self.game = game
        self.c = c

    def _rollout(self, state, rng):
        outcome = self.game.outcome(state)
        if outcome is not None:
            return outcome
        moves = self.game.legal_moves(state)
        # shortcut: one permutation assumes placement games, regenerate moves for games with captures.
        rng.shuffle(moves)
        for move in moves:
            state = self.game.apply_move(state, move)
            outcome = self.game.outcome(state)
            if outcome is not None:
                return outcome
        raise RuntimeError("Rollout exhausted legal moves without a terminal result")

    def select_move(self, state, legal_moves, budget, rng):
        iterations = budget.get("iterations", 1000)
        if type(iterations) is not int or not 1 <= iterations <= 1_000_000:
            raise ValueError("iterations must be an integer in [1, 1000000]")
        if not legal_moves or self.game.outcome(state) is not None:
            raise ValueError("MCTS requires a nonterminal state with legal moves")
        root = _Node(state, state.to_move, list(legal_moves))
        nodes = 1
        for _ in range(iterations):
            node, path = root, [root]
            while not node.untried and node.children:
                node = max(node.children.values(), key=lambda child: uct_score(
                    child.wins, child.visits, node.visits, self.c))
                path.append(node)
            if node.untried:
                move = node.untried.pop(rng.randrange(len(node.untried)))
                next_state = self.game.apply_move(node.state, move)
                child = _Node(next_state, node.state.to_move, self.game.legal_moves(next_state))
                node.children[move] = child
                node = child
                path.append(node)
                nodes += 1
            outcome = self._rollout(node.state, rng)
            for visited in path:
                visited.record(outcome)
        # Final play maximizes visits, not UCT or the noisiest estimated win rate.
        move = min(root.children, key=lambda m: (-root.children[m].visits, m))
        return Decision(move, {
            "nodes": nodes, "iterations": root.visits, "c": self.c, "rollout": "random",
            "candidates": [
                {"move": m, "wins": child.wins, "visits": child.visits,
                 "score": child.wins / child.visits,
                 "uct": uct_score(child.wins, child.visits, root.visits, self.c)}
                for m, child in sorted(root.children.items())
            ],
        })
