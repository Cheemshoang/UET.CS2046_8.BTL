import time

from src.contracts import Decision
from src.games.evaluation import candidates, evaluate, point_score, winning_cells
from src.strategies.connect_n_rollout import tic_choices

WIN = 1_000_000_000
EXACT = 0
LOWER_BOUND = 1
UPPER_BOUND = 2
EVAL_MODES = ("heuristic", "nnue", "pure_nnue")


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
        pvs=False,
        quiescence=False,
        eval_mode="heuristic",
        nnue_weights=None,
        use_cpp=True,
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
        if type(pvs) is not bool:
            raise ValueError("pvs must be a boolean")
        if type(quiescence) is not bool:
            raise ValueError("quiescence must be a boolean")
        if eval_mode not in EVAL_MODES:
            raise ValueError(f"eval_mode must be one of {EVAL_MODES}")
        if type(use_cpp) is not bool:
            raise ValueError("use_cpp must be a boolean")

        self.game = game
        self.max_candidates = max_candidates
        self.alpha_beta = alpha_beta
        self.move_ordering = move_ordering
        self.iterative_deepening = iterative_deepening
        self.use_tt = use_tt or pvs
        self.radius = radius
        self.pvs = pvs
        self.quiescence = quiescence
        self.eval_mode = eval_mode
        self.nnue_weights = nnue_weights
        self.use_cpp = use_cpp
        self.tt = {}
        self._nnue = None

    def _get_nnue(self):
        if self._nnue is None:
            from src.neural.nnue import get_nnue
            self._nnue = get_nnue(self.game.name, self.nnue_weights)
        return self._nnue

    def _state_key(self, position):
        if position.zobrist:
            max_hm = getattr(self.game, "max_halfmoves", 120)
            if position.halfmove_clock >= max_hm - 10:
                return (position.zobrist, position.to_move, position.halfmove_clock)
            return (position.zobrist, position.to_move)
        return (position.board, position.to_move)

    def _leaf_value(self, position) -> int:
        game = self.game
        if game.name == "gomoku":
            black, white = game.to_bitboards(position.board)
            own, enemy = (black, white) if position.to_move == 1 else (white, black)
            occupied = own | enemy
            if winning_cells(game, own, occupied):
                return WIN - 1
            if winning_cells(game, enemy, occupied).bit_count() >= 2:
                return -WIN + 2
        if self.eval_mode == "nnue":
            nnue_v = self._get_nnue().evaluate(position)
            nnue_scale = 75 if game.name == "xiangqi" else (3_500 if game.name == "gomoku" else 300)
            return evaluate(game, position) + int(round(nnue_v * nnue_scale))
        return evaluate(game, position)

    def select_move(self, state, legal_moves, budget, rng):
        started = time.perf_counter()
        game = self.game
        is_small = getattr(game, "size", None) == 3
        default_d = 9 if is_small else (3 if self.pvs else 2)
        max_depth = min(budget.get("depth", default_d), len(legal_moves) if is_small else 64)
        if type(max_depth) is not int or max_depth < 1:
            raise ValueError("depth must be a positive integer")
        if not legal_moves:
            raise ValueError("Minimax requires at least one legal move")

        # Delegate SOTA PVS / NNUE search to native C++17 engine when available
        if self.use_cpp and (self.pvs or self.eval_mode in ("nnue", "pure_nnue")):
            try:
                from src.neural.cpp_bridge import cpp_search_move
                cpp_decision = cpp_search_move(
                    game=game,
                    state=state,
                    legal_moves=legal_moves,
                    max_depth=max_depth,
                    timeout_seconds=float(budget.get("timeout_seconds", 10)),
                    max_candidates=self.max_candidates,
                    radius=self.radius,
                    alpha_beta=self.alpha_beta,
                    pvs=self.pvs,
                    quiescence=self.quiescence,
                    iterative_deepening=self.iterative_deepening or self.pvs,
                    eval_mode=self.eval_mode,
                    nnue_weights=self.nnue_weights,
                    rng=rng,
                )
                if cpp_decision is not None:
                    return cpp_decision
            except Exception:
                if self.eval_mode == "pure_nnue":
                    raise
                pass

        if self.eval_mode == "pure_nnue":
            raise RuntimeError("pure_nnue requires the native C++ backend; refusing heuristic fallback")

        timeout_seconds = budget.get("timeout_seconds", 10)
        time_limited = "move_seconds" in budget
        safe_deadline = (started if time_limited else time.perf_counter()) + float(timeout_seconds) * 0.85
        nodes, cutoffs = 0, 0
        can_abort_depth = False
        killers = [[None, None] for _ in range(128)]
        if self.use_tt:
            self.tt.clear()

        def _is_quiet(position, move):
            if getattr(game, "name", "") == "xiangqi":
                return position.board[move[2] * 9 + move[3]] == 0
            return True

        def moves(position, tt_move=None, ply=0):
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

            if self.pvs and ply < len(killers):
                k1, k2 = killers[ply]
                ks = [k for k in (k1, k2) if k is not None and k in cands and k != tt_move]
                if ks:
                    cands = ks + [m for m in cands if m not in ks]
            if tt_move is not None and tt_move in cands:
                cands = [tt_move] + [m for m in cands if m != tt_move]
            return cands

        def quiesce(position, alpha, beta, q_depth, ply):
            nonlocal nodes, cutoffs
            nodes += 1
            if can_abort_depth and (time_limited or (nodes & 255) == 0) and time.perf_counter() >= safe_deadline:
                raise _SearchTimeout()
            result = game.outcome(position)
            if result is not None:
                return 0 if result == 0 else result * position.to_move * (WIN - ply)

            if q_depth >= 4:
                return self._leaf_value(position)

            if getattr(game, "name", "") == "xiangqi":
                from src.games.xiangqi_eval import PIECE_VALUES, _min_attacker_value
                board = position.board
                p = position.to_move
                in_chk = game.is_in_check(board, p)
                if in_chk:
                    evasions = candidates(game, position, limit=8)
                    if not evasions:
                        return -(WIN - ply)
                    best_q = -float("inf")
                    for mv in evasions:
                        val = -quiesce(game.apply_trusted_move(position, mv), -beta, -alpha, q_depth + 1, ply + 1)
                        if val > best_q:
                            best_q = val
                        if val > alpha:
                            alpha = val
                        if alpha >= beta:
                            cutoffs += 1
                            break
                    return best_q

                stand_pat = self._leaf_value(position)
                if stand_pat >= beta:
                    cutoffs += 1
                    return stand_pat
                if stand_pat > alpha:
                    alpha = stand_pat

                # Generate non-losing tactical captures ordered by MVV-LVA
                legal = game.legal_moves(position)
                caps = []
                b_list = list(board)
                for mv in legal:
                    fr, fc, tr, tc = mv
                    victim = board[tr * 9 + tc]
                    if victim == 0:
                        continue
                    piece = board[fr * 9 + fc]
                    v_vic = PIECE_VALUES[abs(victim)]
                    v_att = PIECE_VALUES[abs(piece)]
                    if v_vic < v_att:
                        from_i, to_i = fr * 9 + fc, tr * 9 + tc
                        b_list[from_i] = 0
                        b_list[to_i] = piece
                        enemy_recap = _min_attacker_value(b_list, tr, tc, -p)
                        own_def = _min_attacker_value(b_list, tr, tc, p, exclude_idx=to_i) if enemy_recap else 0
                        b_list[from_i] = piece
                        b_list[to_i] = victim
                        loss = v_att if (enemy_recap and not own_def) else (max(0, v_att - enemy_recap) if enemy_recap else 0)
                        if v_vic - loss < 0:
                            continue
                    caps.append((10 * v_vic - v_att, mv))

                caps.sort(key=lambda item: (-item[0], item[1]))
                best_q = stand_pat
                for _, mv in caps[:6]:
                    val = -quiesce(game.apply_trusted_move(position, mv), -beta, -alpha, q_depth + 1, ply + 1)
                    if val > best_q:
                        best_q = val
                    if val > alpha:
                        alpha = val
                    if alpha >= beta:
                        cutoffs += 1
                        break
                return best_q

            if getattr(game, "name", "") == "gomoku":
                black, white = game.to_bitboards(position.board)
                own, enemy = (black, white) if position.to_move == 1 else (white, black)
                occupied = own | enemy
                if winning_cells(game, own, occupied):
                    return WIN - ply - 1
                enemy_threats = winning_cells(game, enemy, occupied)
                cnt = enemy_threats.bit_count()
                if cnt >= 2:
                    return -(WIN - ply - 2)
                if cnt == 1:
                    bit_idx = (enemy_threats & -enemy_threats).bit_length() - 1
                    forced_mv = divmod(bit_idx, game.size)
                    return -quiesce(game.apply_move(position, forced_mv), -beta, -alpha, q_depth + 1, ply + 1)

            return self._leaf_value(position)

        def search(position, remaining, alpha, beta, ply=0):
            nonlocal nodes, cutoffs
            if remaining == 0 and self.quiescence:
                return quiesce(position, alpha, beta, 0, ply)

            nodes += 1
            if can_abort_depth and (time_limited or (nodes & 255) == 0) and time.perf_counter() >= safe_deadline:
                raise _SearchTimeout()
            result = game.outcome(position)
            if result is not None:
                return 0 if result == 0 else result * position.to_move * (WIN + remaining)
            if remaining == 0:
                return self._leaf_value(position)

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
            cand_moves = moves(position, tt_move=tt_move, ply=ply)
            if not cand_moves:
                return self._leaf_value(position)

            for idx, move in enumerate(cand_moves):
                child = game.apply_move(position, move)
                if self.alpha_beta and self.pvs and idx > 0 and math.isfinite(alpha):
                    value = -search(child, remaining - 1, -alpha - 1, -alpha, ply + 1)
                    if alpha < value < beta:
                        value = -search(child, remaining - 1, -beta, -alpha, ply + 1)
                elif self.alpha_beta:
                    value = -search(child, remaining - 1, -beta, -alpha, ply + 1)
                else:
                    value = -search(child, remaining - 1, -float("inf"), float("inf"), ply + 1)

                if value > best:
                    best = value
                    best_move_local = move
                if self.alpha_beta:
                    alpha = max(alpha, value)
                    if alpha >= beta:
                        cutoffs += 1
                        if self.pvs and ply < len(killers) and _is_quiet(position, move):
                            if killers[ply][0] != move:
                                killers[ply][1] = killers[ply][0]
                                killers[ply][0] = move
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

        import math

        def run_root_depth(target_depth, root_order):
            root_scored = []
            root_alpha = -float("inf")
            for idx, move in enumerate(root_order):
                child = game.apply_move(state, move)
                if self.pvs and self.alpha_beta and idx > 0 and math.isfinite(root_alpha):
                    value = -search(child, target_depth - 1, -root_alpha - 1, -root_alpha, 1)
                    if value > root_alpha:
                        value = -search(child, target_depth - 1, -float("inf"), -root_alpha, 1)
                    else:
                        value = min(value, root_alpha - 1)
                else:
                    # Full window at root in baseline mode preserves exact score of every candidate
                    value = -search(child, target_depth - 1, -float("inf"), float("inf"), 1)
                if value > root_alpha:
                    root_alpha = value
                root_scored.append((value, move))
            return root_scored

        root_moves = moves(state, ply=0)
        completed_depth = max_depth
        use_id = self.iterative_deepening or self.pvs
        if use_id and max_depth > 1:
            scored = [(0, root_moves[0])] if time_limited else []
            if time_limited:
                completed_depth = 0
            pv_move = None
            for d in range(1, max_depth + 1):
                if d > 1 and time.perf_counter() >= safe_deadline:
                    break
                can_abort_depth = time_limited or d > 1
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
            "pvs": self.pvs,
            "quiescence": self.quiescence,
            "eval_mode": self.eval_mode,
            "use_tt": self.use_tt,
            "iterative_deepening": use_id,
            "candidate_limit": None if is_small else self.max_candidates,
            "candidates": [{"move": m, "score": v} for v, m in scored],
        })
