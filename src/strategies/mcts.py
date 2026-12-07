import math
from dataclasses import dataclass, field

from src.contracts import Decision, Move, State
from src.games.evaluation import candidates, evaluate, point_score
from src.strategies.connect_n_rollout import heuristic_rollout, tic_choices

UCT_VARIANTS = ("standard", "no_sqrt", "no_log", "ucb1_tuned", "progressive_bias")
ROLLOUT_POLICIES = ("random", "heuristic")
TREE_POLICIES = ("all", "heuristic")


def uct_score(wins, visits, parent_visits, c, variant="standard", prior=0.0, bias_weight=1.0):
    if visits == 0:
        return math.inf
    mean = wins / visits
    if variant == "standard":
        return mean + c * math.sqrt(math.log(parent_visits) / visits)
    if variant == "no_sqrt":
        return mean + c * (math.log(parent_visits) / visits)
    if variant == "no_log":
        return mean + c * math.sqrt(1.0 / visits)
    if variant == "ucb1_tuned":
        ln_n = math.log(parent_visits)
        variance_bound = mean * (1.0 - mean) + math.sqrt(2.0 * ln_n / visits)
        return mean + c * math.sqrt((ln_n / visits) * min(0.25, variance_bound))
    if variant == "progressive_bias":
        return mean + c * math.sqrt(math.log(parent_visits) / visits) + (bias_weight * prior) / (visits + 1.0)
    raise ValueError(f"Unsupported uct_variant: {variant}")


@dataclass
class _Node:
    state: State
    player: int
    untried: list[Move]
    children: dict[Move, "_Node"] = field(default_factory=dict)
    visits: int = 0
    wins: float = 0.0
    prior: float = 0.0

    def record(self, outcome):
        self.visits += 1
        # Each child stores reward for the player who chose its incoming move.
        if outcome in (1, -1, 0):
            self.wins += 0.5 if outcome == 0 else float(outcome == self.player)
        else:
            # Continuous value outcome in [-1.0, 1.0] from player 1's perspective
            self.wins += 0.5 + 0.5 * float(outcome) * self.player


class MCTSAgent:
    def __init__(
        self,
        game,
        c=math.sqrt(2),
        rollout_policy="random",
        uct_variant="standard",
        max_rollout_steps=None,
        bias_weight=1.0,
        tree_policy="all",
    ):
        if type(c) not in (int, float) or not math.isfinite(c) or c < 0:
            raise ValueError("c must be a finite nonnegative number")
        if rollout_policy not in ROLLOUT_POLICIES:
            raise ValueError(f"rollout_policy must be one of {ROLLOUT_POLICIES}")
        if tree_policy not in TREE_POLICIES:
            raise ValueError(f"tree_policy must be one of {TREE_POLICIES}")
        if uct_variant not in UCT_VARIANTS:
            raise ValueError(f"uct_variant must be one of {UCT_VARIANTS}")
        if max_rollout_steps is not None and (type(max_rollout_steps) is not int or max_rollout_steps < 1):
            raise ValueError("max_rollout_steps must be a positive integer")
        if type(bias_weight) not in (int, float) or not math.isfinite(bias_weight):
            raise ValueError("bias_weight must be a finite number")

        self.game = game
        self.c = c
        self.rollout_policy = rollout_policy
        self.tree_policy = tree_policy
        self.uct_variant = uct_variant
        if max_rollout_steps is None:
            self.max_rollout_steps = 60 if getattr(game, "name", "") == "xiangqi" else 225
        else:
            self.max_rollout_steps = max_rollout_steps
        self.bias_weight = float(bias_weight)

    def _tree_moves(self, state, legal_moves):
        legal = list(legal_moves)
        if self.tree_policy == "all" or not legal:
            return legal
        name = getattr(self.game, "name", "")
        if name == "tic_tac_toe":
            black, white = self.game.to_bitboards(state.board)
            own, enemy = (black, white) if state.to_move == 1 else (white, black)
            preferred = [divmod(i, 3) for i in tic_choices(own, enemy)]
        elif name in ("gomoku", "xiangqi"):
            # shortcut: fixed top-8/top-16 caps can miss good moves; widen after tactical failures.
            preferred = candidates(self.game, state, limit=16 if name == "xiangqi" else 8, radius=1)
        else:
            return legal
        allowed = set(legal)
        return [move for move in preferred if move in allowed] or legal

    def _move_prior(self, state: State, move: Move) -> float:
        name = getattr(self.game, "name", "")
        if name in ("tic_tac_toe", "gomoku"):
            atk = point_score(self.game, state.board, move, state.to_move)
            dfn = point_score(self.game, state.board, move, -state.to_move)
            raw = atk + 0.9 * dfn
            return math.tanh(raw / 5000.0)
        if name == "xiangqi":
            from src.games.xiangqi_eval import move_priority
            raw = move_priority(self.game, state, move)
            return math.tanh(raw / 1000.0)
        return 0.0

    def _truncated_value(self, state: State) -> float:
        """Convert static evaluation at cutoff depth into [-1.0, 1.0] from player 1's perspective."""
        score_to_move = evaluate(self.game, state)
        score_p1 = score_to_move * state.to_move
        scale = 2000.0 if getattr(self.game, "name", "") == "xiangqi" else 15000.0
        return math.tanh(score_p1 / scale)

    def _rollout(self, state, rng):
        outcome = self.game.outcome(state)
        if outcome is not None:
            return outcome

        name = getattr(self.game, "name", "")
        is_connect_n = name in ("tic_tac_toe", "gomoku")

        if is_connect_n and self.rollout_policy == "heuristic":
            return heuristic_rollout(self.game, state, rng, self.max_rollout_steps, self._truncated_value)

        # Fast exact bitboard rollout for ConnectN with random policy and full board budget
        if is_connect_n and self.rollout_policy == "random" and self.max_rollout_steps >= self.game.size * self.game.size:
            moves = self.game.legal_moves(state)
            rng.shuffle(moves)
            size = self.game.size
            bb1, bb2 = self.game.to_bitboards(state.board)
            to_move = state.to_move
            has_won = self.game.bitboard_has_won
            for r, c in moves:
                bit = 1 << (r * size + c)
                if to_move == 1:
                    bb1 |= bit
                    if has_won(bb1):
                        return 1
                else:
                    bb2 |= bit
                    if has_won(bb2):
                        return -1
                to_move = -to_move
            return 0

        steps = 0
        fast_apply = getattr(self.game, "apply_trusted_move", self.game.apply_move)
        while steps < self.max_rollout_steps:
            if name == "xiangqi":
                legal = self.game.legal_moves(state)
                if not legal:
                    if self.game._is_repetition_or_fifty_move_draw(state):
                        return 0
                    return -state.to_move
                if self.rollout_policy == "random":
                    move = rng.choice(legal)
                else:
                    from src.games.xiangqi_eval import rollout_move_from_legal
                    move = rollout_move_from_legal(self.game, state, legal, rng)
                state = fast_apply(state, move)
                steps += 1
                continue

            legal = self.game.legal_moves(state)
            if not legal:
                outcome = self.game.outcome(state)
                return 0 if outcome is None else outcome
            move = rng.choice(legal)
            state = self.game.apply_move(state, move)
            outcome = self.game.outcome(state)
            if outcome is not None:
                return outcome
            steps += 1

        if name == "xiangqi":
            if self.game._is_repetition_or_fifty_move_draw(state):
                return 0
            if not self.game._has_legal_move(state.board, state.to_move):
                return -state.to_move
        return self._truncated_value(state)

    def select_move(self, state, legal_moves, budget, rng):
        iterations = budget.get("iterations", 1000)
        if type(iterations) is not int or not 1 <= iterations <= 1_000_000:
            raise ValueError("iterations must be an integer in [1, 1000000]")
        if not legal_moves or self.game.outcome(state) is not None:
            raise ValueError("MCTS requires a nonterminal state with legal moves")

        root_moves = self._tree_moves(state, legal_moves)
        root_candidate_count = len(root_moves)
        root = _Node(state, state.to_move, root_moves)
        nodes = 1
        use_prior = self.uct_variant == "progressive_bias"

        for _ in range(iterations):
            node, path = root, [root]
            while not node.untried and node.children:
                node = max(
                    node.children.values(),
                    key=lambda child: uct_score(
                        child.wins,
                        child.visits,
                        node.visits,
                        self.c,
                        variant=self.uct_variant,
                        prior=child.prior,
                        bias_weight=self.bias_weight,
                    ),
                )
                path.append(node)
            if node.untried:
                move = node.untried.pop(rng.randrange(len(node.untried)))
                next_state = self.game.apply_move(node.state, move)
                prior = self._move_prior(node.state, move) if use_prior else 0.0
                child = _Node(
                    next_state,
                    node.state.to_move,
                    self._tree_moves(next_state, self.game.legal_moves(next_state)),
                    prior=prior,
                )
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
            "nodes": nodes,
            "iterations": root.visits,
            "c": self.c,
            "rollout": self.rollout_policy,
            "uct_variant": self.uct_variant,
            "tree_policy": self.tree_policy,
            "root_legal_count": len(legal_moves),
            "root_candidate_count": root_candidate_count,
            "candidates": [
                {
                    "move": m,
                    "wins": round(child.wins, 4),
                    "visits": child.visits,
                    "score": child.wins / child.visits,
                    "uct": uct_score(
                        child.wins,
                        child.visits,
                        root.visits,
                        self.c,
                        variant=self.uct_variant,
                        prior=child.prior,
                        bias_weight=self.bias_weight,
                    ),
                }
                for m, child in sorted(root.children.items())
            ],
        })
