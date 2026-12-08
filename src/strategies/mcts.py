import math
from dataclasses import dataclass, field

from src.contracts import Decision, Move, State
from src.games.evaluation import candidates, evaluate, point_score
from src.strategies.connect_n_rollout import heuristic_rollout, tic_choices

UCT_VARIANTS = (
    "standard",
    "no_sqrt",
    "no_log",
    "ucb1_tuned",
    "progressive_bias",
    "puct",
    "gumbel",
)
ROLLOUT_POLICIES = ("random", "heuristic", "resnet", "nnue")
TREE_POLICIES = ("all", "heuristic")


def uct_score(wins, visits, parent_visits, c, variant="standard", prior=0.0, bias_weight=1.0):
    if variant in ("puct", "gumbel"):
        q_mean = (wins / visits) if visits > 0 else 0.5
        prob = max(1e-4, float(prior))
        return q_mean + c * prob * (math.sqrt(max(1, parent_visits)) / (1.0 + visits))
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
    child_priors: dict[Move, float] | None = None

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
        weights_path=None,
        gumbel_max_actions=8,
        gumbel_scale=1.0,
        tree_policy="all",
        pure_neural=False,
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
        if type(gumbel_max_actions) is not int or gumbel_max_actions < 2:
            raise ValueError("gumbel_max_actions must be an integer >= 2")
        if type(gumbel_scale) not in (int, float) or not math.isfinite(gumbel_scale) or gumbel_scale < 0:
            raise ValueError("gumbel_scale must be a finite nonnegative number")

        self.game = game
        self.c = c
        self.rollout_policy = rollout_policy
        self.tree_policy = tree_policy
        self.uct_variant = uct_variant
        if max_rollout_steps is None:
            game_name = getattr(game, "name", "")
            if game_name == "xiangqi":
                self.max_rollout_steps = 60
            elif game_name == "gomoku" and rollout_policy == "heuristic":
                self.max_rollout_steps = 36
            else:
                self.max_rollout_steps = 225
        else:
            self.max_rollout_steps = max_rollout_steps
        self.bias_weight = float(bias_weight)
        self.weights_path = weights_path
        self.gumbel_max_actions = gumbel_max_actions
        self.gumbel_scale = float(gumbel_scale)
        self.pure_neural = bool(pure_neural)
        self._resnet = None
        self._nnue = None

    def _get_resnet(self):
        if self._resnet is None:
            from src.neural.resnet import get_resnet
            self._resnet = get_resnet(self.game.name, weights_path=self.weights_path)
        return self._resnet

    def _get_nnue(self):
        if self._nnue is None:
            from src.neural.nnue import get_nnue
            self._nnue = get_nnue(self.game.name, weights_path=self.weights_path)
        return self._nnue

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

    def _heuristic_prior_distribution(self, state: State, legal_moves: list[Move]) -> dict[Move, float]:
        if not legal_moves:
            return {}
        if getattr(self.game, "name", "") == "gomoku":
            board = state.board
            near = set()
            for idx, sq in enumerate(board):
                if sq:
                    r0, c0 = divmod(idx, 15)
                    for r in range(max(0, r0 - 2), min(15, r0 + 3)):
                        for c in range(max(0, c0 - 2), min(15, c0 + 3)):
                            if not board[r * 15 + c]:
                                near.add((r, c))
            if not near:
                near.add((7, 7))
            raw = [2.5 * self._move_prior(state, mv) if mv in near else -6.0 for mv in legal_moves]
        else:
            raw = [2.5 * self._move_prior(state, mv) for mv in legal_moves]
        m_val = max(raw)
        exps = [math.exp(r - m_val) for r in raw]
        denom = sum(exps) or 1.0
        return {mv: e / denom for mv, e in zip(legal_moves, exps)}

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

        if self.rollout_policy == "nnue":
            val_to_move = self._get_nnue().evaluate(state)
            return float(val_to_move * state.to_move)

        if self.rollout_policy == "resnet":
            _, val_to_move = self._get_resnet().evaluate_single(state, [])
            return float(val_to_move * state.to_move)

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

    def _puct_select_or_expand(self, node: _Node) -> tuple[list[_Node], _Node]:
        """Traverse down from `node` using PUCT, expanding at most one new leaf."""
        path = [node]
        cur = node
        fast_apply = getattr(self.game, "apply_trusted_move", self.game.apply_move)
        while True:
            if cur.untried and cur.child_priors is not None:
                # Expand all legal moves lazily ranked by PUCT (including unvisited moves with visits=0)
                best_mv = None
                best_sc = -float("inf")
                for mv, p_val in cur.child_priors.items():
                    ch = cur.children.get(mv)
                    if ch is None:
                        sc = uct_score(0.0, 0, max(1, cur.visits), self.c, variant="puct", prior=p_val)
                    else:
                        sc = uct_score(ch.wins, ch.visits, max(1, cur.visits), self.c, variant="puct", prior=ch.prior)
                    if sc > best_sc:
                        best_sc = sc
                        best_mv = mv
                if best_mv not in cur.children:
                    cur.untried.remove(best_mv)
                    nxt = fast_apply(cur.state, best_mv)
                    nxt_legal = self._tree_moves(nxt, self.game.legal_moves(nxt))
                    child = _Node(nxt, cur.state.to_move, list(nxt_legal), prior=cur.child_priors[best_mv])
                    cur.children[best_mv] = child
                    path.append(child)
                    return path, child
                cur = cur.children[best_mv]
                path.append(cur)
                continue

            if not cur.children:
                return path, cur

            cur = max(
                cur.children.values(),
                key=lambda ch: uct_score(ch.wins, ch.visits, max(1, cur.visits), self.c, variant="puct", prior=ch.prior),
            )
            path.append(cur)

    def _populate_priors_and_eval_batch(self, leaves: list[_Node], rng) -> list[float]:
        """Evaluate a batch of leaves (batched on GPU when rollout_policy == 'resnet') and attach child_priors."""
        outcomes = [None] * len(leaves)
        resnet_indices = []
        resnet_states = []
        resnet_legals = []

        for idx, leaf in enumerate(leaves):
            term = self.game.outcome(leaf.state)
            if term is not None:
                leaf.child_priors = {}
                leaf.untried.clear()
                outcomes[idx] = term
            elif self.rollout_policy == "resnet":
                resnet_indices.append(idx)
                resnet_states.append(leaf.state)
                resnet_legals.append(list(leaf.untried) if leaf.child_priors is None else [])
            else:
                if leaf.child_priors is None:
                    leaf.child_priors = self._heuristic_prior_distribution(leaf.state, leaf.untried)
                outcomes[idx] = self._rollout(leaf.state, rng)

        if resnet_indices:
            resnet = self._get_resnet()
            batch_out = resnet.evaluate_batch(resnet_states, resnet_legals)
            is_gomoku = getattr(self.game, "name", "") == "gomoku"
            if is_gomoku:
                from src.games.evaluation import winning_cells
            for idx, (probs, val_to_move) in zip(resnet_indices, batch_out):
                leaf = leaves[idx]
                if leaf.child_priors is None:
                    if self.pure_neural:
                        leaf.child_priors = {m: probs.get(m, 0.0) for m in leaf.untried}
                    else:
                        h_probs = self._heuristic_prior_distribution(leaf.state, leaf.untried)
                        w_nn = (0.96 if getattr(self.game, "name", "") == "xiangqi" else 0.85) if resnet.has_trained_weights else 0.35
                        leaf.child_priors = {
                            m: w_nn * probs.get(m, 0.0) + (1.0 - w_nn) * h_probs.get(m, 0.0)
                            for m in leaf.untried
                        }
                if is_gomoku and not self.pure_neural:
                    b_bb, w_bb = self.game.to_bitboards(leaf.state.board)
                    own_bb, opp_bb = (b_bb, w_bb) if leaf.state.to_move == 1 else (w_bb, b_bb)
                    occ = own_bb | opp_bb
                    if winning_cells(self.game, own_bb, occ):
                        val_to_move = 0.99
                    elif winning_cells(self.game, opp_bb, occ).bit_count() >= 2:
                        val_to_move = -0.99
                outcomes[idx] = float(val_to_move * leaf.state.to_move)

        return outcomes

    def _select_move_gumbel_or_puct(self, state: State, legal_moves: list[Move], iterations: int, rng) -> Decision:
        root = _Node(state, state.to_move, list(legal_moves))
        nodes = 1

        # Evaluate root priors & root value once (with tactical threat safeguard)
        if getattr(self.game, "name", "") in ("tic_tac_toe", "gomoku"):
            from src.games.evaluation import candidates as tactical_cands, FIVE, point_score as ps_fn
            imm_wins = [m for m in legal_moves if ps_fn(self.game, state.board, m, state.to_move) >= FIVE]
            if imm_wins:
                chosen = imm_wins[0]
                return Decision(chosen, {
                    "nodes": 2,
                    "iterations": iterations,
                    "c": self.c,
                    "rollout": self.rollout_policy,
                    "uct_variant": self.uct_variant,
                    "policy_target": [[list(m), 1.0 if m == chosen else 0.0] for m in legal_moves],
                    "candidates": [{"move": chosen, "wins": float(iterations), "visits": iterations, "score": 1.0, "uct": 1.0 + self.c}],
                })
            imm_blocks = [m for m in legal_moves if ps_fn(self.game, state.board, m, -state.to_move) >= FIVE]
        elif getattr(self.game, "name", "") == "xiangqi":
            from src.games.xiangqi_eval import find_immediate_wins
            imm_wins = find_immediate_wins(self.game, state, legal_moves)
            if imm_wins:
                chosen = imm_wins[0]
                return Decision(chosen, {
                    "nodes": 2,
                    "iterations": iterations,
                    "c": self.c,
                    "rollout": self.rollout_policy,
                    "uct_variant": self.uct_variant,
                    "policy_target": [[list(m), 1.0 if m == chosen else 0.0] for m in legal_moves],
                    "candidates": [{"move": chosen, "wins": float(iterations), "visits": iterations, "score": 1.0, "uct": 1.0 + self.c}],
                })
            imm_blocks = []
        else:
            imm_blocks = []

        if self.rollout_policy == "resnet":
            resnet = self._get_resnet()
            r_probs, root_val = resnet.evaluate_single(state, legal_moves)
            if self.pure_neural:
                root_priors = {m: r_probs.get(m, 0.0) for m in legal_moves}
            else:
                h_probs = self._heuristic_prior_distribution(state, legal_moves)
                w_nn = (0.96 if getattr(self.game, "name", "") == "xiangqi" else 0.85) if resnet.has_trained_weights else 0.35
                root_priors = {m: w_nn * r_probs.get(m, 0.0) + (1.0 - w_nn) * h_probs.get(m, 0.0) for m in legal_moves}
            root_val = float(root_val)
        elif self.rollout_policy == "nnue":
            root_priors = self._heuristic_prior_distribution(state, legal_moves)
            root_val = float(self._get_nnue().evaluate(state))
        else:
            root_priors = self._heuristic_prior_distribution(state, legal_moves)
            root_val = float(self._truncated_value(state) * state.to_move)

        if imm_blocks and not self.pure_neural:
            block_set = set(imm_blocks)
            boost = 1.0 / len(imm_blocks)
            root_priors = {m: (0.85 * boost + 0.15 * root_priors[m]) if m in block_set else (0.15 * root_priors[m]) for m in legal_moves}
            tot_p = sum(root_priors.values()) or 1.0
            root_priors = {m: p / tot_p for m, p in root_priors.items()}

        root.child_priors = root_priors
        fast_apply = getattr(self.game, "apply_trusted_move", self.game.apply_move)

        if self.uct_variant == "puct":
            for _ in range(iterations):
                path, leaf = self._puct_select_or_expand(root)
                if len(path) > 1 and leaf.visits == 0:
                    nodes += 1
                outcome = self._populate_priors_and_eval_batch([leaf], rng)[0]
                for visited in path:
                    visited.record(outcome)
            chosen = min(root.children, key=lambda m: (-root.children[m].visits, m))
            policy_target = [
                [list(m), round(root.children[m].visits / max(1, root.visits), 6)]
                for m in legal_moves
                if m in root.children
            ]
        else:
            # Gumbel AlphaZero: Gumbel-Top-m + Sequential Halving at root, batched across disjoint subtrees
            logits = {m: math.log(max(1e-8, root_priors.get(m, 1e-8))) for m in legal_moves}
            gumbels = {}
            for m in legal_moves:
                if self.gumbel_scale == 0.0:
                    gumbels[m] = 0.0
                else:
                    u = min(1.0 - 1e-12, max(1e-12, rng.random()))
                    gumbels[m] = self.gumbel_scale * (-math.log(-math.log(u)))

            m_init = min(self.gumbel_max_actions, len(legal_moves), iterations)
            active = sorted(legal_moves, key=lambda m: (-(gumbels[m] + logits[m]), m))[:m_init]

            if len(legal_moves) == 1:
                active = list(legal_moves)

            num_phases = max(1, math.ceil(math.log2(len(active)))) if len(active) > 1 else 1
            sims_done = 0

            def _mixed_value_stm() -> float:
                """Mixed value approximation v_mix (Danihelka et al., ICLR 2022, Eq. 11) in state.to_move's perspective."""
                vis_n = 0
                pi_sum = 0.0
                pi_q_sum = 0.0
                for mv, ch in root.children.items():
                    if ch.visits > 0:
                        q_mv = 2.0 * (ch.wins / ch.visits) - 1.0
                        p_mv = root_priors.get(mv, 0.0)
                        vis_n += ch.visits
                        pi_sum += p_mv
                        pi_q_sum += p_mv * q_mv
                if vis_n > 0 and pi_sum > 1e-8:
                    q_bar = pi_q_sum / pi_sum
                    return (root_val + vis_n * q_bar) / (1.0 + vis_n)
                return root_val

            for phase_idx in range(num_phases):
                rem = iterations - sims_done
                if rem <= 0:
                    break
                phases_left = num_phases - phase_idx
                phase_budget = rem if phases_left == 1 else max(1, rem // phases_left)

                step_offset = 0
                while step_offset < phase_budget:
                    chunk = min(len(active), phase_budget - step_offset)
                    batch_paths = []
                    batch_leaves = []

                    for j in range(chunk):
                        mv = active[(step_offset + j) % len(active)]
                        ch = root.children.get(mv)
                        if ch is None:
                            if mv in root.untried:
                                root.untried.remove(mv)
                            nxt = fast_apply(state, mv)
                            nxt_legal = self._tree_moves(nxt, self.game.legal_moves(nxt))
                            ch = _Node(nxt, state.to_move, list(nxt_legal), prior=root_priors[mv])
                            root.children[mv] = ch
                            nodes += 1
                            batch_paths.append([root, ch])
                            batch_leaves.append(ch)
                        else:
                            sub_path, leaf = self._puct_select_or_expand(ch)
                            if len(sub_path) > 1 and leaf.visits == 0:
                                nodes += 1
                            batch_paths.append([root] + sub_path)
                            batch_leaves.append(leaf)

                    outcomes = self._populate_priors_and_eval_batch(batch_leaves, rng)
                    for path, out in zip(batch_paths, outcomes):
                        for visited in path:
                            visited.record(out)

                    step_offset += chunk
                    sims_done += chunk

                if phase_idx < num_phases - 1 and len(active) > 1:
                    max_n = max((root.children[m].visits for m in active if m in root.children), default=1)
                    v_mix = _mixed_value_stm()
                    scored_active = []
                    for m in active:
                        ch = root.children.get(m)
                        q_hat = (2.0 * (ch.wins / ch.visits) - 1.0) if (ch and ch.visits > 0) else v_mix
                        sigma_q = (50.0 + max_n) * 0.15 * q_hat
                        scored_active.append((gumbels[m] + logits[m] + sigma_q, m))
                    scored_active.sort(key=lambda item: (-item[0], item[1]))
                    keep = max(1, (len(active) + 1) // 2)
                    active = [m for _, m in scored_active[:keep]]

            max_n_final = max((ch.visits for ch in root.children.values()), default=1)
            v_mix_final = _mixed_value_stm()
            if len(active) == 1:
                chosen = active[0]
            else:
                def _final_gumbel_key(m):
                    ch = root.children.get(m)
                    q_hat = (2.0 * (ch.wins / ch.visits) - 1.0) if (ch and ch.visits > 0) else v_mix_final
                    sigma_q = (50.0 + max_n_final) * 0.15 * q_hat
                    return (-(gumbels[m] + logits[m] + sigma_q), -(ch.visits if ch else 0), m)
                chosen = min(active, key=_final_gumbel_key)

            # Completed Policy Target (Danihelka et al., ICLR 2022) for RL policy head training
            completed_logits = []
            for m in legal_moves:
                ch = root.children.get(m)
                q_hat = (2.0 * (ch.wins / ch.visits) - 1.0) if (ch and ch.visits > 0) else v_mix_final
                sigma_q = (50.0 + max_n_final) * 0.15 * q_hat
                completed_logits.append(logits[m] + sigma_q)
            max_cl = max(completed_logits)
            cl_exps = [math.exp(cl - max_cl) for cl in completed_logits]
            cl_sum = sum(cl_exps) or 1.0
            policy_target = [
                [list(m), round(e / cl_sum, 6)]
                for m, e in zip(legal_moves, cl_exps)
            ]

        return Decision(chosen, {
            "nodes": nodes,
            "iterations": root.visits,
            "c": self.c,
            "rollout": self.rollout_policy,
            "uct_variant": self.uct_variant,
            "policy_target": policy_target,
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
                        variant="puct",
                        prior=child.prior,
                        bias_weight=self.bias_weight,
                    ),
                }
                for m, child in sorted(root.children.items())
                if child.visits > 0
            ],
        })

    def select_move(self, state, legal_moves, budget, rng):
        iterations = budget.get("iterations", 1000)
        if type(iterations) is not int or not 1 <= iterations <= 1_000_000:
            raise ValueError("iterations must be an integer in [1, 1000000]")
        if not legal_moves or self.game.outcome(state) is not None:
            raise ValueError("MCTS requires a nonterminal state with legal moves")

        root_moves = self._tree_moves(state, legal_moves)
        root_candidate_count = len(root_moves)
        if self.uct_variant in ("puct", "gumbel"):
            decision = self._select_move_gumbel_or_puct(state, root_moves, iterations, rng)
            decision.metrics.update(
                tree_policy=self.tree_policy,
                root_legal_count=len(legal_moves),
                root_candidate_count=root_candidate_count,
            )
            return decision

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
