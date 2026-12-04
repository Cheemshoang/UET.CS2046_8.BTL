"""League Self-Play & Cross-Engine Reinforcement Learning Trainer (GPU + C++17 Actors).

Co-trains both SOTA empires simultaneously across generations:
  1. Dual-Head AlphaZero ResNet (`src/neural/weights/resnet_<game>.pt`, FP32 portable)
  2. SOTA Sparse NNUE (`src/neural/weights/nnue_<game>.nnue`, C++17 compatible)

Supports multi-hour resumable runs:
  python scripts/train_league_rl.py --game all --generations 5
  python scripts/train_league_rl.py --game gomoku --hours 4 --resume
"""

import argparse
from collections import deque
import csv
import math
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.contracts import State
from src.games.evaluation import evaluate as heuristic_evaluate
from src.games.registry import create_game
from src.neural.cpp_bridge import reload_cpp_lib
from src.neural.nnue import (
    NNUEEvaluator,
    clear_nnue_cache,
    default_nnue_path,
    extract_features,
    phase_bucket,
)
from src.neural.nnue_torch import TorchNNUE
from src.neural.resnet import (
    AlphaZeroResNet,
    RESNET_SPECS,
    clear_resnet_cache,
    default_resnet_path,
    encode_state_planes,
    move_to_action_id,
)
from src.strategies.mcts import MCTSAgent
from src.strategies.minimax import MinimaxAgent


def _game_spec(name: str) -> dict:
    if name == "tic_tac_toe":
        return {"name": "tic_tac_toe", "size": 3, "connect": 3}
    if name == "gomoku":
        return {"name": "gomoku", "size": 15, "connect": 5}
    if name == "xiangqi":
        return {"name": "xiangqi"}
    raise ValueError(f"Unsupported game: {name}")


def _transform_rc(r: int, c: int, size: int, sym: int) -> tuple[int, int]:
    if sym == 0:
        return r, c
    if sym == 1:
        return c, size - 1 - r
    if sym == 2:
        return size - 1 - r, size - 1 - c
    if sym == 3:
        return size - 1 - c, r
    if sym == 4:
        return r, size - 1 - c
    if sym == 5:
        return size - 1 - c, size - 1 - r
    if sym == 6:
        return size - 1 - r, c
    return c, r


def augment_trajectory_step(game_name: str, state: State, legal_moves: list, policy_pairs: list, value_target: float):
    """Yield symmetry-augmented `(aug_state, aug_legal, aug_policy_pairs, value_target)` tuples."""
    if game_name in ("tic_tac_toe", "gomoku"):
        size = 3 if game_name == "tic_tac_toe" else 15
        for sym in range(8):
            new_board = [0] * (size * size)
            for idx, stone in enumerate(state.board):
                if stone:
                    r, c = divmod(idx, size)
                    nr, nc = _transform_rc(r, c, size, sym)
                    new_board[nr * size + nc] = stone
            new_last = None
            if state.last_move is not None:
                nr, nc = _transform_rc(state.last_move[0], state.last_move[1], size, sym)
                new_last = (nr, nc)
            aug_state = State(tuple(new_board), state.to_move, new_last)
            aug_legal = [_transform_rc(m[0], m[1], size, sym) for m in legal_moves]
            aug_pol = [(_transform_rc(m[0], m[1], size, sym), float(p)) for m, p in policy_pairs]
            yield aug_state, aug_legal, aug_pol, value_target
    else:
        # Xiangqi left-right mirror symmetry
        yield state, [tuple(m) for m in legal_moves], [(tuple(m), float(p)) for m, p in policy_pairs], value_target
        mir_board = [0] * 90
        for r in range(10):
            for c in range(9):
                mir_board[r * 9 + (8 - c)] = state.board[r * 9 + c]
        mir_last = None
        if state.last_move is not None:
            fr, fc, tr, tc = state.last_move
            mir_last = (fr, 8 - fc, tr, 8 - tc)
        mir_state = State(tuple(mir_board), state.to_move, mir_last, halfmove_clock=state.halfmove_clock)
        mir_legal = [(m[0], 8 - m[1], m[2], 8 - m[3]) for m in legal_moves]
        mir_pol = [((m[0], 8 - m[1], m[2], 8 - m[3]), float(p)) for m, p in policy_pairs]
        yield mir_state, mir_legal, mir_pol, value_target


def _pvs_candidates_to_policy(game_name: str, candidates: list[dict], legal_moves: list) -> tuple[list, float]:
    if not candidates:
        u = 1.0 / max(1, len(legal_moves))
        return [(mv, u) for mv in legal_moves], 0.0
    scale = 1500.0 if game_name == "xiangqi" else 8000.0
    best_sc = max(float(c["score"]) for c in candidates)
    search_v = math.tanh(best_sc / (scale * 4.0))
    if best_sc >= 5e8:
        search_v = 1.0
    elif best_sc <= -5e8:
        search_v = -1.0

    raw_map = {tuple(c["move"]): float(c["score"]) / scale for c in candidates}
    min_r = min(raw_map.values()) - 2.0
    logits = [raw_map.get(tuple(mv), min_r) for mv in legal_moves]
    m_l = max(logits)
    exps = [math.exp(max(-30.0, l - m_l)) for l in logits]
    s_e = sum(exps) or 1.0
    return [(mv, e / s_e) for mv, e in zip(legal_moves, exps)], search_v


def play_league_episode(
    game,
    mode: str,
    az_bot: MCTSAgent,
    pvs_bot: MinimaxAgent,
    opp_bot,
    az_iters: int,
    pvs_depth: int,
    explore_plies: int,
    rng: random.Random,
    outcome_weight: float = 0.65,
) -> tuple[list, int]:
    """Play one self-play or cross-engine episode and return `(trajectory_steps, outcome_p1)`."""
    state = game.initial_state()
    steps = []
    ply = 0
    max_plies = 9 if game.name == "tic_tac_toe" else (70 if game.name == "gomoku" else 90)
    swap = rng.random() < 0.5

    while game.outcome(state) is None and ply < max_plies:
        legal = game.legal_moves(state)
        if not legal:
            break

        if mode == "az_selfplay":
            active_bot = az_bot
            is_mcts = True
        elif mode == "cross_duel":
            use_az = (state.to_move == 1) ^ swap
            active_bot = az_bot if use_az else pvs_bot
            is_mcts = use_az
        else:
            # Hall-of-fame / challenger duel
            use_main = (state.to_move == 1) ^ swap
            active_bot = (az_bot if ply % 2 == 0 else pvs_bot) if use_main else opp_bot
            is_mcts = isinstance(active_bot, MCTSAgent)

        if is_mcts:
            dec = active_bot.select_move(state, legal, {"iterations": az_iters, "timeout_seconds": 30}, rng)
            pol_raw = dec.metrics.get("policy_target")
            if pol_raw:
                pol_pairs = [(tuple(item[0]), float(item[1])) for item in pol_raw]
            else:
                tot_v = max(1, sum(c["visits"] for c in dec.metrics["candidates"]))
                v_map = {tuple(c["move"]): c["visits"] / tot_v for c in dec.metrics["candidates"]}
                pol_pairs = [(mv, v_map.get(mv, 0.0)) for mv in legal]
            best_c = max(dec.metrics["candidates"], key=lambda c: c["visits"])
            search_v = 2.0 * float(best_c["score"]) - 1.0
        else:
            dec = active_bot.select_move(state, legal, {"depth": pvs_depth, "timeout_seconds": 30}, rng)
            pol_pairs, search_v = _pvs_candidates_to_policy(game.name, dec.metrics["candidates"], legal)

        # Exploratory opening move selection to diversify self-play coverage
        chosen_move = dec.move
        if ply < explore_plies and len(pol_pairs) > 1:
            if rng.random() < 0.15:
                chosen_move = rng.choice(legal)
            else:
                moves_only = [m for m, _ in pol_pairs]
                weights = [max(1e-5, p) ** 0.85 for _, p in pol_pairs]
                chosen_move = rng.choices(moves_only, weights=weights, k=1)[0]

        steps.append((state, legal, pol_pairs, float(search_v)))
        state = game.apply_move(state, chosen_move)
        ply += 1

    final_out = game.outcome(state)
    if final_out is None:
        # Adjudicate truncated long game smoothly in [-1, 1] from Player 1's perspective
        scale = 2500.0 if game.name == "xiangqi" else 15000.0
        raw_p1 = heuristic_evaluate(game, state) * state.to_move
        z_p1 = math.tanh(raw_p1 / scale)
        discrete_out = 1 if z_p1 > 0.25 else (-1 if z_p1 < -0.25 else 0)
    else:
        z_p1 = float(final_out)
        discrete_out = int(final_out)

    labeled = []
    for st, legal, pol_pairs, search_v in steps:
        z_stm = z_p1 * st.to_move
        target_v = max(-1.0, min(1.0, outcome_weight * z_stm + (1.0 - outcome_weight) * search_v))
        labeled.append((st, legal, pol_pairs, target_v))

    return labeled, discrete_out


def train_resnet_epoch(
    model: AlphaZeroResNet,
    optimizer: torch.optim.Optimizer,
    samples: list,
    device: torch.device,
    batch_size: int = 128,
    rng: random.Random | None = None,
) -> tuple[float, float]:
    model.train()
    in_ch, rows, cols, num_actions, _, _ = RESNET_SPECS[model.game_name]
    indices = list(range(len(samples)))
    if rng is not None:
        rng.shuffle(indices)
    else:
        random.shuffle(indices)

    total_v_loss = 0.0
    total_p_loss = 0.0
    batches = 0

    for start in range(0, len(indices), batch_size):
        batch_ids = indices[start : start + batch_size]
        if len(batch_ids) < 2:
            continue
        b_len = len(batch_ids)
        x_flat = []
        pi_target = torch.zeros((b_len, num_actions), dtype=torch.float32)
        legal_mask = torch.full((b_len, num_actions), -1e9, dtype=torch.float32)
        v_target = torch.empty(b_len, dtype=torch.float32)

        for row_i, s_idx in enumerate(batch_ids):
            planes, legal_ids, pol_id_probs, y_val = samples[s_idx]
            x_flat.append(planes)
            for aid in legal_ids:
                legal_mask[row_i, aid] = 0.0
            for aid, prob in pol_id_probs:
                pi_target[row_i, aid] += prob
            row_sum = float(pi_target[row_i].sum().item())
            if row_sum > 0:
                pi_target[row_i] /= row_sum
            v_target[row_i] = y_val

        x_t = torch.tensor(x_flat, dtype=torch.float32, device=device).view(b_len, in_ch, rows, cols)
        pi_t = pi_target.to(device)
        mask_t = legal_mask.to(device)
        v_t = v_target.to(device)

        optimizer.zero_grad()
        logits, v_pred = model(x_t)
        masked_logits = logits + mask_t
        log_probs = F.log_softmax(masked_logits, dim=1)

        p_loss = -(pi_t * log_probs).sum(dim=1).mean()
        v_loss = F.mse_loss(v_pred, v_t)
        loss = v_loss + p_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimizer.step()

        total_v_loss += float(v_loss.item())
        total_p_loss += float(p_loss.item())
        batches += 1

    model.eval()
    denom = max(1, batches)
    return total_v_loss / denom, total_p_loss / denom


def train_nnue_epoch(
    model: TorchNNUE,
    optimizer: torch.optim.Optimizer,
    nnue_samples: list,
    device: torch.device,
    batch_size: int = 256,
    rng: random.Random | None = None,
) -> float:
    model.train()
    indices = list(range(len(nnue_samples)))
    if rng is not None:
        rng.shuffle(indices)
    else:
        random.shuffle(indices)

    total_loss = 0.0
    batches = 0

    for start in range(0, len(indices), batch_size):
        batch_ids = indices[start : start + batch_size]
        if not batch_ids:
            continue
        us_flat, us_off = [], []
        th_flat, th_off = [], []
        bkts, ys = [], []

        for s_idx in batch_ids:
            fu, ft, bkt, y_val = nnue_samples[s_idx]
            us_off.append(len(us_flat))
            us_flat.extend(fu)
            th_off.append(len(th_flat))
            th_flat.extend(ft)
            bkts.append(bkt)
            ys.append(y_val)

        us_i = torch.tensor(us_flat, dtype=torch.long, device=device)
        us_o = torch.tensor(us_off, dtype=torch.long, device=device)
        th_i = torch.tensor(th_flat, dtype=torch.long, device=device)
        th_o = torch.tensor(th_off, dtype=torch.long, device=device)
        b_t = torch.tensor(bkts, dtype=torch.long, device=device)
        y_t = torch.tensor(ys, dtype=torch.float32, device=device)

        optimizer.zero_grad()
        pred = model(us_i, us_o, th_i, th_o, b_t)
        loss = F.mse_loss(pred, y_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimizer.step()

        total_loss += float(loss.item())
        batches += 1

    model.eval()
    return total_loss / max(1, batches)


def evaluate_arena(game, challenger_bot, challenger_budget: dict, baseline_bot, baseline_budget: dict, games: int = 8, seed: int = 9000) -> float:
    """Play side-balanced arena games and return challenger score rate in [0.0, 1.0]."""
    score = 0.0
    max_plies = 9 if game.name == "tic_tac_toe" else (80 if game.name == "gomoku" else 100)
    for idx in range(games):
        rng = random.Random(seed + idx)
        challenger_side = 1 if idx % 2 == 0 else -1
        state = game.initial_state()
        plies = 0
        while game.outcome(state) is None and plies < max_plies:
            legal = game.legal_moves(state)
            if not legal:
                break
            if state.to_move == challenger_side:
                dec = challenger_bot.select_move(state, legal, challenger_budget, rng)
            else:
                dec = baseline_bot.select_move(state, legal, baseline_budget, rng)
            state = game.apply_move(state, dec.move)
            plies += 1
        out = game.outcome(state)
        if out is None or out == 0:
            score += 0.5
        elif out == challenger_side:
            score += 1.0
    return score / max(1, games)


def _score_to_elo_delta(score_rate: float) -> float:
    clipped = min(0.985, max(0.015, score_rate))
    return round(-400.0 * math.log10(1.0 / clipped - 1.0), 1)


def run_training_for_game(
    game_name: str,
    generations: int = 4,
    games_per_gen: int = 16,
    epochs_per_gen: int = 4,
    max_hours: float | None = None,
    resume: bool = False,
    warm_start: bool = True,
    seed: int = 42,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    game = create_game(_game_spec(game_name))
    rng = random.Random(seed)
    torch.manual_seed(seed)

    ckpt_dir = ROOT / "runs" / "rl_checkpoints" / game_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hof_dir = ckpt_dir / "hof"
    hof_dir.mkdir(parents=True, exist_ok=True)

    resnet_out = default_resnet_path(game_name)
    nnue_out = default_nnue_path(game_name)
    resnet_out.parent.mkdir(parents=True, exist_ok=True)

    resnet_model = AlphaZeroResNet(game_name).to(device)
    if resume and resnet_out.is_file():
        ck = torch.load(resnet_out, map_location=device, weights_only=True)
        resnet_model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)

    if resume and nnue_out.is_file():
        nnue_ev = NNUEEvaluator.load(game_name, nnue_out)
    else:
        nnue_ev = NNUEEvaluator.create_initialized(game_name, seed=seed)
        nnue_ev.save(nnue_out)
    nnue_model = TorchNNUE.from_evaluator(nnue_ev).to(device)

    opt_resnet = torch.optim.AdamW(resnet_model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    opt_nnue = torch.optim.AdamW(nnue_model.parameters(), lr=1.8e-3, weight_decay=1e-5)

    az_buffer = deque(maxlen=40000)
    nnue_buffer = deque(maxlen=40000)

    # Game-appropriate training search budgets
    if game_name == "tic_tac_toe":
        az_iters, pvs_depth, explore_plies, arena_games = 36, 9, 4, 10
        base_mcts = MCTSAgent(game, c=1.4, rollout_policy="random", uct_variant="standard")
        base_mcts_budget = {"iterations": 64, "timeout_seconds": 10}
    elif game_name == "gomoku":
        az_iters, pvs_depth, explore_plies, arena_games = 32, 3, 6, 8
        base_mcts = MCTSAgent(game, c=1.4, rollout_policy="random", uct_variant="standard")
        base_mcts_budget = {"iterations": 120, "timeout_seconds": 20}
    else:
        az_iters, pvs_depth, explore_plies, arena_games = 24, 3, 6, 6
        base_mcts = MCTSAgent(game, c=1.4, rollout_policy="random", uct_variant="standard")
        base_mcts_budget = {"iterations": 64, "timeout_seconds": 20}

    base_mm = MinimaxAgent(game, max_candidates=12 if game_name == "xiangqi" else 8, alpha_beta=True, pvs=False)
    base_mm_budget = {"depth": 9 if game_name == "tic_tac_toe" else 2, "timeout_seconds": 20}

    # Save initial weights so actors can load them immediately
    torch.save({"model": resnet_model.state_dict(), "game": game_name}, resnet_out)
    nnue_model.export(nnue_out)
    clear_resnet_cache()
    clear_nnue_cache()
    reload_cpp_lib()

    csv_path = ckpt_dir / "rl_history.csv"
    write_header = not (resume and csv_path.is_file())
    start_time = time.perf_counter()
    deadline = (start_time + max_hours * 3600.0) if max_hours is not None else None

    print(f"\n=== League Self-Play RL [{game_name}] on {device} ===")
    gen = 0
    while True:
        if max_hours is not None:
            if time.perf_counter() >= deadline and gen >= 1:
                break
        elif gen >= generations:
            break
        gen += 1
        gen_t0 = time.perf_counter()

        az_actor = MCTSAgent(
            game,
            c=1.5,
            rollout_policy="resnet",
            uct_variant="gumbel",
            weights_path=str(resnet_out),
            gumbel_max_actions=8,
            gumbel_scale=1.0,
        )
        # Warm-start Gen 1 cross-duel uses fast tactical PVS teacher if requested, then switches to full NNUE PVS
        pvs_eval_mode = "heuristic" if (warm_start and gen == 1) else "nnue"
        pvs_actor = MinimaxAgent(
            game,
            max_candidates=12 if game_name == "xiangqi" else 8,
            alpha_beta=True,
            pvs=True,
            quiescence=True,
            eval_mode=pvs_eval_mode,
            nnue_weights=str(nnue_out),
            use_cpp=True,
        )

        hof_files = sorted(hof_dir.glob("resnet_gen_*.pt"))
        if hof_files:
            hof_pick = rng.choice(hof_files)
            opp_bot = MCTSAgent(game, c=1.5, rollout_policy="resnet", uct_variant="gumbel", weights_path=str(hof_pick))
        else:
            opp_bot = MCTSAgent(game, c=1.4, rollout_policy="heuristic", uct_variant="standard")

        new_positions = 0
        for g_idx in range(games_per_gen):
            r_pick = g_idx % 10
            if r_pick < 5:
                mode = "az_selfplay"
            elif r_pick < 8:
                mode = "cross_duel"
            else:
                mode = "hof_duel"

            traj, _ = play_league_episode(
                game=game,
                mode=mode,
                az_bot=az_actor,
                pvs_bot=pvs_actor,
                opp_bot=opp_bot,
                az_iters=az_iters,
                pvs_depth=pvs_depth,
                explore_plies=explore_plies,
                rng=rng,
            )
            for st, legal, pol_pairs, y_val in traj:
                for aug_st, aug_legal, aug_pol, aug_y in augment_trajectory_step(game_name, st, legal, pol_pairs, y_val):
                    planes = encode_state_planes(game_name, aug_st)
                    legal_ids = [move_to_action_id(game_name, mv, aug_st.to_move) for mv in aug_legal]
                    pol_ids = [(move_to_action_id(game_name, mv, aug_st.to_move), pr) for mv, pr in aug_pol]
                    az_buffer.append((planes, legal_ids, pol_ids, aug_y))

                    fu = extract_features(game_name, aug_st.board, aug_st.to_move)
                    ft = extract_features(game_name, aug_st.board, -aug_st.to_move)
                    bkt = phase_bucket(game_name, aug_st.board)
                    nnue_buffer.append((fu, ft, bkt, aug_y))
                    new_positions += 1

        az_samples = list(az_buffer)
        nnue_samples = list(nnue_buffer)
        v_loss, p_loss, n_loss = 0.0, 0.0, 0.0
        for _ in range(epochs_per_gen):
            v_loss, p_loss = train_resnet_epoch(resnet_model, opt_resnet, az_samples, device, batch_size=128, rng=rng)
            n_loss = train_nnue_epoch(nnue_model, opt_nnue, nnue_samples, device, batch_size=256, rng=rng)

        # Export updated FP32 portable checkpoints and refresh caches
        torch.save({"model": resnet_model.cpu().state_dict(), "game": game_name, "generation": gen}, resnet_out)
        resnet_model.to(device)
        nnue_model.export(nnue_out)
        shutil.copy2(resnet_out, hof_dir / f"resnet_gen_{gen:03d}.pt")
        clear_resnet_cache()
        clear_nnue_cache()
        reload_cpp_lib()

        # Arena evaluation (deterministic low-noise Gumbel & C++ PVS+NNUE vs baselines)
        az_eval_bot = MCTSAgent(
            game,
            c=1.5,
            rollout_policy="resnet",
            uct_variant="gumbel",
            weights_path=str(resnet_out),
            gumbel_max_actions=8,
            gumbel_scale=0.15,
        )
        pvs_eval_bot = MinimaxAgent(
            game,
            max_candidates=12 if game_name == "xiangqi" else 8,
            alpha_beta=True,
            pvs=True,
            quiescence=True,
            eval_mode="nnue",
            nnue_weights=str(nnue_out),
            use_cpp=True,
        )
        az_score = evaluate_arena(
            game,
            az_eval_bot,
            {"iterations": max(32, az_iters * 2), "timeout_seconds": 20},
            base_mcts,
            base_mcts_budget,
            games=arena_games,
            seed=9000 + gen * 100,
        )
        pvs_score = evaluate_arena(
            game,
            pvs_eval_bot,
            {"depth": 9 if game_name == "tic_tac_toe" else 3, "timeout_seconds": 20},
            base_mm,
            base_mm_budget,
            games=arena_games,
            seed=9500 + gen * 100,
        )

        elapsed_total = round(time.perf_counter() - start_time, 1)
        gen_sec = round(time.perf_counter() - gen_t0, 1)
        az_elo = 1500.0 + _score_to_elo_delta(az_score)
        pvs_elo = 1500.0 + _score_to_elo_delta(pvs_score)

        row = {
            "generation": gen,
            "elapsed_sec": elapsed_total,
            "buffer_positions": len(az_buffer),
            "resnet_v_loss": round(v_loss, 4),
            "resnet_p_loss": round(p_loss, 4),
            "nnue_loss": round(n_loss, 4),
            "gumbel_resnet_score_pct": round(100.0 * az_score, 1),
            "pvs_nnue_score_pct": round(100.0 * pvs_score, 1),
            "gumbel_est_elo": round(az_elo, 1),
            "pvs_est_elo": round(pvs_elo, 1),
        }
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                write_header = False
            writer.writerow(row)

        print(
            f"[Gen {gen:02d} | {gen_sec:.1f}s] +{new_positions} pos (buf={len(az_buffer)}) | "
            f"AZ_loss=(v:{v_loss:.4f}, p:{p_loss:.4f}) NNUE_loss={n_loss:.4f} | "
            f"GumbelResNet={100*az_score:.1f}% (Elo~{az_elo:.0f}) | "
            f"PVS+NNUE={100*pvs_score:.1f}% (Elo~{pvs_elo:.0f})",
            flush=True,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="League Self-Play RL Trainer for AlphaZero ResNet & SOTA NNUE")
    parser.add_argument("--game", choices=["tic_tac_toe", "gomoku", "xiangqi", "all"], default="all")
    parser.add_argument("--generations", type=int, default=4, help="Number of RL generations per game")
    parser.add_argument("--games-per-gen", type=int, default=16, help="Self-play & cross-engine games per generation")
    parser.add_argument("--epochs", type=int, default=4, help="GPU training epochs per generation")
    parser.add_argument("--hours", type=float, default=None, help="Optional wall-clock training budget in hours")
    parser.add_argument("--resume", action="store_true", help="Resume from existing saved weights")
    parser.add_argument("--tabula-rasa", action="store_true", help="Disable Gen-1 tactical warm-start")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    games = ["tic_tac_toe", "gomoku", "xiangqi"] if args.game == "all" else [args.game]
    per_game_hours = (args.hours / len(games)) if args.hours is not None else None

    for g in games:
        run_training_for_game(
            game_name=g,
            generations=args.generations,
            games_per_gen=args.games_per_gen,
            epochs_per_gen=args.epochs,
            max_hours=per_game_hours,
            resume=args.resume,
            warm_start=not args.tabula_rasa,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
