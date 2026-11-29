import time

from src.contracts import Decision
from src.games.evaluation import candidates, evaluate, point_score, winning_cells
from src.strategies.connect_n_rollout import tic_choices

WIN = 1_000_000_000
EXACT = 0
LOWER_BOUND = 1
UPPER_BOUND = 2


class _SearchTimeout(Exception):
    pass


class MinimaxAgent:
    def __init__(
        self,
        game,
        max_candidates=8,
        alpha_beta=True,
        move_ordering=True,
        iterative_deepening=False,
        use_tt=False,
        radius=1,
    ):
        if type(max_candidates) is not int or not 1 <= max_candidates <= 225:
            raise ValueError("max_candidates must be an integer in [1, 225]")
        if type(alpha_beta) is not bool:
            raise ValueError("alpha_beta must be a boolean")
        if type(move_ordering) is not bool:
            raise ValueError("move_ordering must be a boolean")
        if type(iterative_deepening) is not bool:
            raise ValueError("iterative_deepening must be a boolean")
        if type(use_tt) is not bool:
            raise ValueError("use_tt must be a boolean")
        if type(radius) is not int or not 1 <= radius <= 4:
            raise ValueError("radius must be an integer in [1, 4]")
        self.game = game
        self.max_candidates = max_candidates
        self.alpha_beta = alpha_beta
        self.move_ordering = move_ordering
        self.iterative_deepening = iterative_deepening
        self.use_tt = use_tt
        self.radius = radius
        self.tt = {}

    def _state_key(self, position):
        if position.zobrist:
            max_hm = getattr(self.game, "max_halfmoves", 120)
            if position.halfmove_clock >= max_hm - 10:
                return (position.zobrist, position.to_move, position.halfmove_clock)
            return (position.zobrist, position.to_move)
        return (position.board, position.to_move)

    def select_move(self, state, legal_moves, budget, rng):
        game = self.game
        is_small = getattr(game, "size", None) == 3
        max_depth = min(budget.get("depth", 9 if is_small else 2), len(legal_moves))
        if type(max_depth) is not int or max_depth < 1:
            raise ValueError("depth must be a positive integer")
        if not legal_moves:
            raise ValueError("Minimax requires at least one legal move")

        timeout_seconds = budget.get("timeout_seconds", 10)
        safe_deadline = time.perf_counter() + float(timeout_seconds) * 0.85
        nodes, cutoffs = 0, 0
        can_abort_depth = False
        if self.use_tt:
            self.tt.clear()

        def moves(position, tt_move=None):
            if is_small:
                base = game.legal_moves(position)
                if self.move_ordering and len(base) > 1:
                    board = position.board
                    p = position.to_move
                    black, white = game.to_bitboards(board)
                    own, enemy = (black, white) if p == 1 else (white, black)
                    preferred = tic_choices(own, enemy)
                    base = sorted(
                        base,
                        key=lambda m: (
                            0 if m == tt_move else 1,
                            m[0] * 3 + m[1] not in preferred,
                            -(point_score(game, board, m, p) + point_score(game, board, m, -p)),
                            0 if m == (1, 1) else (1 if m in ((0, 0), (0, 2), (2, 0), (2, 2)) else 2),
                            m,
                        ),
                    )
                elif tt_move is not None and tt_move in base:
                    base = [tt_move] + [m for m in base if m != tt_move]
                return base
            if not self.move_ordering and getattr(game, "name", "") != "xiangqi":
                cands = sorted(candidates(game, position, self.max_candidates, radius=self.radius))
            else:
                cands = candidates(game, position, self.max_candidates, radius=self.radius)
            if not self.move_ordering and getattr(game, "name", "") == "xiangqi":
                cands = sorted(cands)
            if tt_move is not None and tt_move in cands:
                cands = [tt_move] + [m for m in cands if m != tt_move]
            return cands

        def search(position, remaining, alpha, beta):
            nonlocal nodes, cutoffs
            nodes += 1
            if can_abort_depth and (nodes & 255) == 0 and time.perf_counter() >= safe_deadline:
                raise _SearchTimeout()
            result = game.outcome(position)
            if result is not None:
                return 0 if result == 0 else result * position.to_move * (WIN + remaining)
            if remaining == 0:
                if game.name == "gomoku":
                    black, white = game.to_bitboards(position.board)
                    own, enemy = (black, white) if position.to_move == 1 else (white, black)
                    occupied = own | enemy
                    if winning_cells(game, own, occupied):
                        return WIN - 1
                    if winning_cells(game, enemy, occupied).bit_count() >= 2:
                        return -WIN + 2
                return evaluate(game, position)

            orig_alpha = alpha
            tt_move = None
            key = None
            if self.use_tt:
                key = self._state_key(position)
                entry = self.tt.get(key)
                if entry is not None:
                    tt_depth, tt_val, tt_flag, tt_move = entry
                    if tt_depth >= remaining:
                        if not self.alpha_beta:
                            if tt_flag == EXACT:
                                return tt_val
                        else:
                            if tt_flag == EXACT:
                                return tt_val
                            elif tt_flag == LOWER_BOUND:
                                alpha = max(alpha, tt_val)
                            elif tt_flag == UPPER_BOUND:
                                beta = min(beta, tt_val)
                            if alpha >= beta:
                                cutoffs += 1
                                return tt_val

            best = -float("inf")
            best_move_local = None
            cand_moves = moves(position, tt_move=tt_move)
            if not cand_moves:
                return evaluate(game, position)

            for move in cand_moves:
                child = game.apply_move(position, move)
                if self.alpha_beta:
                    value = -search(child, remaining - 1, -beta, -alpha)
                else:
                    value = -search(child, remaining - 1, -float("inf"), float("inf"))
                if value > best:
                    best = value
                    best_move_local = move
                if self.alpha_beta:
                    alpha = max(alpha, value)
                    if alpha >= beta:
                        cutoffs += 1
                        break

            if self.use_tt and key is not None:
                if not self.alpha_beta:
                    flag = EXACT
                elif best <= orig_alpha:
                    flag = UPPER_BOUND
                elif best >= beta:
                    flag = LOWER_BOUND
                else:
                    flag = EXACT
                self.tt[key] = (remaining, best, flag, best_move_local)
            return best

        def run_root_depth(target_depth, root_order):
            root_scored = []
            for move in root_order:
                child = game.apply_move(state, move)
                # Full window at root gives every candidate its true exact score while search() prunes interior nodes
                value = -search(child, target_depth - 1, -float("inf"), float("inf"))
                root_scored.append((value, move))
            return root_scored

        root_moves = moves(state)
        completed_depth = max_depth
        if self.iterative_deepening and max_depth > 1:
            scored = []
            pv_move = None
            for d in range(1, max_depth + 1):
                if d > 1 and time.perf_counter() >= safe_deadline:
                    break
                can_abort_depth = d > 1
                ordered_root = (
                    [pv_move] + [m for m in root_moves if m != pv_move]
                    if pv_move is not None and pv_move in root_moves
                    else list(root_moves)
                )
                try:
                    scored = run_root_depth(d, ordered_root)
                except _SearchTimeout:
                    break
                completed_depth = d
                best_val = max(v for v, _ in scored)
                pv_move = next(m for v, m in scored if v == best_val)
        else:
            scored = run_root_depth(max_depth, root_moves)

        best = max(value for value, _ in scored)
        tied_best = sorted([move for value, move in scored if value == best])
        move = rng.choice(tied_best)
        return Decision(move, {
            "nodes": nodes,
            "cutoffs": cutoffs,
            "depth": completed_depth,
            "alpha_beta": self.alpha_beta,
            "use_tt": self.use_tt,
            "iterative_deepening": self.iterative_deepening,
            "candidate_limit": None if is_small else self.max_candidates,
            "candidates": [{"move": m, "score": v} for v, m in scored],
        })
