"""League Self-Play & Cross-Engine Reinforcement Learning Trainer (GPU + C++17 Actors).

Co-trains both SOTA empires simultaneously across generations:
  1. Dual-Head AlphaZero ResNet (`src/neural/weights/resnet_<game>.pt`, FP32 portable)
  2. SOTA Sparse NNUE (`src/neural/weights/nnue_<game>.nnue`, C++17 compatible)

Supports single-command 24h multi-game runs with:
  - Automatic 15-minute cap on 3x3 Tic-Tac-Toe, dedicating remaining GPU+CPU compute
    interleaved across Gomoku (15x15) and Xiangqi (9x10).
  - Immutable milestone freezing (`0h, 0.5h, 1h, 2h, 3h, 6h, 12h, 24h`) of both
    `resnet_*.pt` and `nnue_*.nnue` into `runs/league_rl/milestones/<tag>/`.
  - Automatic live milestone Elo evaluation & CSV/Markdown table export.
  - Seamless `--resume` via `runs/league_rl/session_state.json`.

Usage:
  python scripts/train_league_rl.py --game all --hours 24
  python scripts/train_league_rl.py --game all --hours 24 --resume
"""

import argparse
from collections import deque
import csv
from datetime import datetime, timezone
import json
import math
import os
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

from scripts.evaluate_milestones import (
    evaluate_single_milestone_gauntlet,
    format_milestone_tag,
    write_milestone_reports,
)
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

DEFAULT_24H_MILESTONES = "0,0.5,1,2,3,6,12,24"


def _atomic_replace_with_retry(tmp_path: Path, dst_path: Path, retries: int = 6):
    last_err = None
    for attempt in range(retries):
        try:
            os.replace(tmp_path, dst_path)
            return
        except (OSError, PermissionError) as exc:
            last_err = exc
            time.sleep(0.05 * (2 ** attempt))
    if last_err is not None:
        raise last_err


def _atomic_torch_save(payload, target: Path, retries: int = 6):
    dst = Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        torch.save(payload, tmp)
        _atomic_replace_with_retry(tmp, dst, retries=retries)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_text(target: Path, content: str, retries: int = 6):
    dst = Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        _atomic_replace_with_retry(tmp, dst, retries=retries)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _safe_copy2(src: Path, dst: Path, retries: int = 6):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        last_err = None
        for attempt in range(retries):
            try:
                shutil.copy2(src, tmp)
                _atomic_replace_with_retry(tmp, dst, retries=retries)
                return
            except (OSError, PermissionError) as exc:
                last_err = exc
                time.sleep(0.05 * (2 ** attempt))
        if last_err is not None:
            raise last_err
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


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
    if not candidates or not legal_moves:
        u = 1.0 / max(1, len(legal_moves))
        return [(mv, u) for mv in legal_moves], 0.0
    val_scale = 1500.0 if game_name == "xiangqi" else 8000.0
    best_sc = max(float(c["score"]) for c in candidates)
    search_v = math.tanh(best_sc / (val_scale * 4.0))
    if best_sc >= 5e8 or best_sc >= 500_000:
        search_v = 1.0
    elif best_sc <= -5e8 or best_sc <= -500_000:
        search_v = -1.0

    temp = 40.0 if game_name == "xiangqi" else (1500.0 if game_name == "gomoku" else 200.0)
    cand_scores = {tuple(c["move"]): float(c["score"]) for c in candidates}
    cand_exps = {mv: math.exp(max(-20.0, (sc - best_sc) / temp)) for mv, sc in cand_scores.items()}
    cand_sum = sum(cand_exps.values()) or 1.0

    non_cand_count = sum(1 for mv in legal_moves if tuple(mv) not in cand_exps)
    if non_cand_count > 0:
        cand_mass = 0.99
        tail_prob = 0.01 / non_cand_count
    else:
        cand_mass = 1.0
        tail_prob = 0.0

    pol = []
    for mv in legal_moves:
        key = tuple(mv)
        if key in cand_exps:
            pol.append((mv, cand_mass * (cand_exps[key] / cand_sum)))
        else:
            pol.append((mv, tail_prob))
    return pol, search_v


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
    max_plies = 9 if game.name == "tic_tac_toe" else (70 if game.name == "gomoku" else 130)
    swap = rng.random() < 0.5

    eff_pvs_depth = pvs_depth if game.name == "tic_tac_toe" else (min(4, pvs_depth + 1) if mode == "pvs_selfplay" else pvs_depth)
    eff_explore_plies = min(max_plies, explore_plies + 2) if mode == "pvs_selfplay" else explore_plies

    while game.outcome(state) is None and ply < max_plies:
        legal = game.legal_moves(state)
        if not legal:
            break

        if mode == "az_selfplay":
            active_bot = az_bot
            is_mcts = True
        elif mode == "pvs_selfplay":
            active_bot = pvs_bot
            is_mcts = False
        elif mode == "cross_duel":
            use_az = (state.to_move == 1) ^ swap
            active_bot = az_bot if use_az else pvs_bot
            is_mcts = use_az
        else:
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
            dec = active_bot.select_move(state, legal, {"depth": eff_pvs_depth, "timeout_seconds": 30}, rng)
            pol_pairs, search_v = _pvs_candidates_to_policy(game.name, dec.metrics["candidates"], legal)

        chosen_move = dec.move
        if ply < eff_explore_plies and len(pol_pairs) > 1:
            rand_prob = 0.20 if (mode == "pvs_selfplay" and ply < 2) else 0.15
            if rng.random() < rand_prob:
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
        scale = 900.0 if game.name == "xiangqi" else 12000.0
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
        if out is None and game.name == "xiangqi":
            ev = heuristic_evaluate(game, state) * state.to_move
            if ev >= 400:
                out = 1
            elif ev <= -400:
                out = -1
        if out is None or out == 0:
            score += 0.5
        elif out == challenger_side:
            score += 1.0
    return score / max(1, games)


def _score_to_elo_delta(score_rate: float) -> float:
    clipped = min(0.985, max(0.015, score_rate))
    return round(-400.0 * math.log10(1.0 / clipped - 1.0), 1)


def _prune_hof_directory(hof_dir: Path, max_keep: int = 0):
    """Optionally bound Hall-of-Fame checkpoint count; `max_keep <= 0` keeps 100% of saved generations."""
    if max_keep is None or max_keep <= 0:
        return
    res_files = sorted(hof_dir.glob("resnet_gen_*.pt"))
    if len(res_files) <= max_keep:
        return
    # Preserve gen 0001 and the newest (max_keep // 2) checkpoints; drop oldest intermediate entries
    protected = {res_files[0]} | set(res_files[-(max_keep // 2) :])
    removable = [p for p in res_files if p not in protected]
    excess = len(res_files) - max_keep
    for target in removable[:excess]:
        try:
            target.unlink()
        except OSError:
            pass
        nnue_pair = hof_dir / target.name.replace("resnet_", "nnue_").replace(".pt", ".nnue")
        if nnue_pair.is_file():
            try:
                nnue_pair.unlink()
            except OSError:
                pass


class LeagueGameTrainer:
    """Stateful per-game co-trainer supporting interleaved multi-game scheduling & clean resumption."""

    def __init__(
        self,
        game_name: str,
        device: torch.device,
        output_dir: Path,
        weights_dir: Path | None = None,
        games_per_gen: int = 16,
        epochs_per_gen: int = 4,
        mcts_sims: int | None = None,
        resume: bool = False,
        warm_start: bool = True,
        seed: int = 42,
        restored_meta: dict | None = None,
        hof_every: int = 5,
        hof_max_keep: int = 0,
    ):
        self.game_name = game_name
        self.device = device
        self.output_dir = Path(output_dir)
        self.games_per_gen = games_per_gen
        self.epochs_per_gen = epochs_per_gen
        self.resume = resume
        self.warm_start = warm_start
        self.seed = seed
        self.hof_every = max(1, int(hof_every))
        self.hof_max_keep = int(hof_max_keep)

        self.game = create_game(_game_spec(game_name))
        game_seed = seed + {"tic_tac_toe": 101, "gomoku": 202, "xiangqi": 303}[game_name]
        self.rng = random.Random(game_seed)

        self.ckpt_dir = self.output_dir / "checkpoints" / game_name
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.hof_dir = self.ckpt_dir / "hof"
        self.hof_dir.mkdir(parents=True, exist_ok=True)

        if weights_dir is None:
            self.resnet_out = default_resnet_path(game_name)
            self.nnue_out = default_nnue_path(game_name)
        else:
            w_root = Path(weights_dir)
            w_root.mkdir(parents=True, exist_ok=True)
            self.resnet_out = w_root / default_resnet_path(game_name).name
            self.nnue_out = w_root / default_nnue_path(game_name).name
        self.resnet_out.parent.mkdir(parents=True, exist_ok=True)

        self.resnet_model = AlphaZeroResNet(game_name).to(device)
        if resume and self.resnet_out.is_file():
            ck = torch.load(self.resnet_out, map_location=device, weights_only=True)
            self.resnet_model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        else:
            _atomic_torch_save({"model": self.resnet_model.cpu().state_dict(), "game": game_name, "generation": 0}, self.resnet_out)
            self.resnet_model.to(device)

        if resume and self.nnue_out.is_file():
            nnue_ev = NNUEEvaluator.load(game_name, self.nnue_out)
        else:
            nnue_ev = NNUEEvaluator.create_initialized(game_name, seed=game_seed)
            nnue_ev.save(self.nnue_out)
        self.nnue_model = TorchNNUE.from_evaluator(nnue_ev).to(device)

        self.resnet_lr_max = 1.2e-3
        self.resnet_lr_min = 3.0e-4
        self.nnue_lr_max = 1.8e-3
        self.nnue_lr_min = 4.0e-4
        self.opt_resnet = torch.optim.AdamW(self.resnet_model.parameters(), lr=self.resnet_lr_max, weight_decay=1e-4)
        self.opt_nnue = torch.optim.AdamW(self.nnue_model.parameters(), lr=self.nnue_lr_max, weight_decay=1e-5)

        buf_cap = 50000 if game_name == "tic_tac_toe" else 200000
        self.az_buffer = deque(maxlen=buf_cap)
        self.nnue_buffer = deque(maxlen=buf_cap)

        if game_name == "tic_tac_toe":
            self.az_iters, self.pvs_depth, self.explore_plies, self.arena_games = 36, 9, 4, 10
            self.base_mcts = MCTSAgent(self.game, c=1.4, rollout_policy="random", uct_variant="standard")
            self.base_mcts_budget = {"iterations": 64, "timeout_seconds": 10}
        elif game_name == "gomoku":
            self.az_iters, self.pvs_depth, self.explore_plies, self.arena_games = 32, 3, 6, 8
            self.base_mcts = MCTSAgent(self.game, c=1.4, rollout_policy="random", uct_variant="standard")
            self.base_mcts_budget = {"iterations": 120, "timeout_seconds": 20}
        else:
            self.az_iters, self.pvs_depth, self.explore_plies, self.arena_games = 32, 3, 6, 6
            self.base_mcts = MCTSAgent(self.game, c=1.4, rollout_policy="random", uct_variant="standard")
            self.base_mcts_budget = {"iterations": 64, "timeout_seconds": 20}

        if mcts_sims is not None and mcts_sims > 0:
            self.az_iters = int(mcts_sims)

        self.base_mm = MinimaxAgent(
            self.game,
            max_candidates=16 if game_name == "xiangqi" else 8,
            alpha_beta=True,
            pvs=False,
        )
        self.base_mm_budget = {"depth": 9 if game_name == "tic_tac_toe" else 2, "timeout_seconds": 20}

        # Refresh caches after initial weight setup (no redundant double-write)
        clear_resnet_cache()
        clear_nnue_cache()
        reload_cpp_lib()

        meta = restored_meta or {}
        self.gen = int(meta.get("generation", 0))
        self.game_train_seconds = float(meta.get("game_train_seconds", 0.0))
        self.total_positions = int(meta.get("total_positions", 0))
        self.last_v_loss = float(meta.get("resnet_v_loss", 0.0))
        self.last_p_loss = float(meta.get("resnet_p_loss", 0.0))
        self.last_n_loss = float(meta.get("nnue_loss", 0.0))
        self.last_az_score = float(meta.get("last_az_score", 0.5))
        self.last_pvs_score = float(meta.get("last_pvs_score", 0.5))

        self.csv_path = self.ckpt_dir / "rl_history.csv"
        if not resume and self.csv_path.is_file():
            try:
                self.csv_path.unlink()
            except OSError:
                pass
        self._write_header = not (resume and self.csv_path.is_file())

    def set_lr_progress(self, progress: float):
        """Smooth cosine annealing over multi-hour training progress in [0.0, 1.0]."""
        p = max(0.0, min(1.0, progress))
        cos_factor = 0.5 * (1.0 + math.cos(math.pi * p))
        r_lr = self.resnet_lr_min + (self.resnet_lr_max - self.resnet_lr_min) * cos_factor
        n_lr = self.nnue_lr_min + (self.nnue_lr_max - self.nnue_lr_min) * cos_factor
        for pg in self.opt_resnet.param_groups:
            pg["lr"] = r_lr
        for pg in self.opt_nnue.param_groups:
            pg["lr"] = n_lr

    def snapshot_metadata(self) -> dict:
        return {
            "generation": self.gen,
            "game_train_seconds": round(self.game_train_seconds, 2),
            "game_train_hours": round(self.game_train_seconds / 3600.0, 5),
            "total_positions": self.total_positions,
            "resnet_v_loss": round(self.last_v_loss, 4),
            "resnet_p_loss": round(self.last_p_loss, 4),
            "nnue_loss": round(self.last_n_loss, 4),
            "last_az_score": round(self.last_az_score, 4),
            "last_pvs_score": round(self.last_pvs_score, 4),
        }

    def run_one_generation(self, periodic_arena_every: int = 1, cumulative_train_sec: float = 0.0) -> dict:
        self.gen += 1
        gen_t0 = time.perf_counter()

        gumbel_m = max(8, min(16, self.az_iters // 4)) if self.game_name == "xiangqi" else 8
        az_actor = MCTSAgent(
            self.game,
            c=1.5,
            rollout_policy="resnet",
            uct_variant="gumbel",
            weights_path=str(self.resnet_out),
            gumbel_max_actions=gumbel_m,
            gumbel_scale=1.0,
        )
        pvs_eval_mode = "heuristic" if (self.warm_start and self.gen == 1) else "nnue"
        pvs_actor = MinimaxAgent(
            self.game,
            max_candidates=16 if self.game_name == "xiangqi" else 8,
            alpha_beta=True,
            pvs=True,
            quiescence=True,
            eval_mode=pvs_eval_mode,
            nnue_weights=str(self.nnue_out),
            use_cpp=True,
        )

        hof_res = sorted(self.hof_dir.glob("resnet_gen_*.pt"))
        hof_nnue = sorted(self.hof_dir.glob("nnue_gen_*.nnue"))
        def _sample_hof(pool):
            if len(pool) > 24 and self.rng.random() < 0.75:
                return self.rng.choice(pool[-24:])
            return self.rng.choice(pool)

        if hof_res and hof_nnue and self.rng.random() < 0.5:
            hof_pick = _sample_hof(hof_nnue)
            opp_bot = MinimaxAgent(
                self.game,
                max_candidates=16 if self.game_name == "xiangqi" else 8,
                alpha_beta=True,
                pvs=True,
                quiescence=True,
                eval_mode="nnue",
                nnue_weights=str(hof_pick),
                use_cpp=True,
            )
        elif hof_res:
            hof_pick = _sample_hof(hof_res)
            opp_bot = MCTSAgent(
                self.game,
                c=1.5,
                rollout_policy="resnet",
                uct_variant="gumbel",
                weights_path=str(hof_pick),
                gumbel_max_actions=gumbel_m,
            )
        else:
            opp_bot = MCTSAgent(self.game, c=1.4, rollout_policy="heuristic", uct_variant="standard")

        new_positions = 0
        for g_idx in range(self.games_per_gen):
            r_pick = g_idx % 10
            if r_pick < 4:
                mode = "az_selfplay"
            elif r_pick < 6:
                mode = "pvs_selfplay"
            elif r_pick < 8:
                mode = "cross_duel"
            else:
                mode = "hof_duel"

            traj, _ = play_league_episode(
                game=self.game,
                mode=mode,
                az_bot=az_actor,
                pvs_bot=pvs_actor,
                opp_bot=opp_bot,
                az_iters=self.az_iters,
                pvs_depth=self.pvs_depth,
                explore_plies=self.explore_plies,
                rng=self.rng,
            )
            for st, legal, pol_pairs, y_val in traj:
                for aug_st, aug_legal, aug_pol, aug_y in augment_trajectory_step(self.game_name, st, legal, pol_pairs, y_val):
                    planes = encode_state_planes(self.game_name, aug_st)
                    legal_ids = [move_to_action_id(self.game_name, mv, aug_st.to_move) for mv in aug_legal]
                    pol_ids = [(move_to_action_id(self.game_name, mv, aug_st.to_move), pr) for mv, pr in aug_pol]
                    self.az_buffer.append((planes, legal_ids, pol_ids, aug_y))

                    fu = extract_features(self.game_name, aug_st.board, aug_st.to_move)
                    ft = extract_features(self.game_name, aug_st.board, -aug_st.to_move)
                    bkt = phase_bucket(self.game_name, aug_st.board)
                    self.nnue_buffer.append((fu, ft, bkt, aug_y))
                    new_positions += 1

        self.total_positions += new_positions

        az_samples = list(self.az_buffer)
        nnue_samples = list(self.nnue_buffer)
        v_loss, p_loss, n_loss = 0.0, 0.0, 0.0
        for _ in range(self.epochs_per_gen):
            v_loss, p_loss = train_resnet_epoch(self.resnet_model, self.opt_resnet, az_samples, self.device, batch_size=128, rng=self.rng)
            n_loss = train_nnue_epoch(self.nnue_model, self.opt_nnue, nnue_samples, self.device, batch_size=256, rng=self.rng)

        self.last_v_loss = v_loss
        self.last_p_loss = p_loss
        self.last_n_loss = n_loss

        # Export updated FP32 portable checkpoints atomically and refresh caches
        _atomic_torch_save({"model": self.resnet_model.cpu().state_dict(), "game": self.game_name, "generation": self.gen}, self.resnet_out)
        self.resnet_model.to(self.device)
        self.nnue_model.export(self.nnue_out)

        if self.gen == 1 or self.gen % self.hof_every == 0:
            _safe_copy2(self.resnet_out, self.hof_dir / f"resnet_gen_{self.gen:04d}.pt")
            _safe_copy2(self.nnue_out, self.hof_dir / f"nnue_gen_{self.gen:04d}.nnue")
            _prune_hof_directory(self.hof_dir, max_keep=self.hof_max_keep)

        clear_resnet_cache()
        clear_nnue_cache()
        reload_cpp_lib()

        # Quick arena check (every gen early on, then every `periodic_arena_every` gens during long runs)
        ran_arena = (self.gen <= 3) or (periodic_arena_every <= 1) or (self.gen % periodic_arena_every == 0)
        if ran_arena:
            az_eval_bot = MCTSAgent(
                self.game,
                c=1.5,
                rollout_policy="resnet",
                uct_variant="gumbel",
                weights_path=str(self.resnet_out),
                gumbel_max_actions=gumbel_m,
                gumbel_scale=0.15,
            )
            pvs_eval_bot = MinimaxAgent(
                self.game,
                max_candidates=16 if self.game_name == "xiangqi" else 8,
                alpha_beta=True,
                pvs=True,
                quiescence=True,
                eval_mode="nnue",
                nnue_weights=str(self.nnue_out),
                use_cpp=True,
            )
            self.last_az_score = evaluate_arena(
                self.game,
                az_eval_bot,
                {"iterations": max(32, self.az_iters * 2), "timeout_seconds": 20},
                self.base_mcts,
                self.base_mcts_budget,
                games=self.arena_games,
                seed=9000 + self.gen * 100,
            )
            self.last_pvs_score = evaluate_arena(
                self.game,
                pvs_eval_bot,
                {"depth": 9 if self.game_name == "tic_tac_toe" else 3, "timeout_seconds": 20},
                self.base_mm,
                self.base_mm_budget,
                games=self.arena_games,
                seed=9500 + self.gen * 100,
            )

        gen_sec = time.perf_counter() - gen_t0
        self.game_train_seconds += gen_sec
        az_elo = 1500.0 + _score_to_elo_delta(self.last_az_score)
        pvs_elo = 1500.0 + _score_to_elo_delta(self.last_pvs_score)

        row = {
            "generation": self.gen,
            "elapsed_sec": round(cumulative_train_sec + gen_sec, 1),
            "game_elapsed_sec": round(self.game_train_seconds, 1),
            "buffer_positions": len(self.az_buffer),
            "total_positions": self.total_positions,
            "resnet_v_loss": round(v_loss, 4),
            "resnet_p_loss": round(p_loss, 4),
            "nnue_loss": round(n_loss, 4),
            "gumbel_resnet_score_pct": round(100.0 * self.last_az_score, 1),
            "pvs_nnue_score_pct": round(100.0 * self.last_pvs_score, 1),
            "gumbel_est_elo": round(az_elo, 1),
            "pvs_est_elo": round(pvs_elo, 1),
        }
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if self._write_header:
                writer.writeheader()
                self._write_header = False
            writer.writerow(row)

        arena_note = "" if ran_arena else " [cached arena]"
        print(
            f"[{self.game_name:11s} | Gen {self.gen:04d} | {gen_sec:5.1f}s] +{new_positions} pos (tot={self.total_positions:,}) | "
            f"AZ=(v:{v_loss:.4f}, p:{p_loss:.4f}) NNUE={n_loss:.4f} | "
            f"Gumbel={100*self.last_az_score:.1f}% PVS+NNUE={100*self.last_pvs_score:.1f}%{arena_note}",
            flush=True,
        )
        return {"gen_sec": gen_sec, "row": row}


def freeze_game_milestone_snapshot(
    output_dir: Path,
    tag: str,
    target_hours: float,
    trainer: LeagueGameTrainer,
) -> tuple[Path, bool]:
    """Freeze an immutable per-game snapshot (`resnet_<short>.pt` + `nnue_<short>.nnue`) + metadata.

    Immutability is enforced per `(tag, game_name)`: once a game is frozen at a milestone,
    its weights and metadata in that milestone folder are never overwritten, while other games
    reaching the same milestone can still be added cleanly into the same milestone folder.
    """
    milestone_dir = Path(output_dir) / "milestones" / tag
    meta_path = milestone_dir / "milestone_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {
            "tag": tag,
            "target_hours": round(target_hours, 6),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "files": [],
            "games": {},
        }

    g_name = trainer.game_name
    r_dst = milestone_dir / trainer.resnet_out.name
    n_dst = milestone_dir / trainer.nnue_out.name
    if g_name in meta.get("games", {}) and r_dst.is_file() and n_dst.is_file():
        print(f"[Milestone {tag} | {g_name}] Already frozen — preserving immutable snapshot.", flush=True)
        return milestone_dir, False

    milestone_dir.mkdir(parents=True, exist_ok=True)
    if trainer.resnet_out.is_file():
        _safe_copy2(trainer.resnet_out, r_dst)
    if trainer.nnue_out.is_file():
        _safe_copy2(trainer.nnue_out, n_dst)

    meta.setdefault("games", {})[g_name] = trainer.snapshot_metadata()
    meta["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    meta["files"] = sorted(
        p.name for p in milestone_dir.iterdir() if p.is_file() and p.name != "milestone_meta.json" and not p.name.endswith(".tmp")
    )
    _atomic_write_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False))
    print(
        f"\n>>> [Milestone {tag} | {g_name}] Froze dedicated {trainer.game_train_seconds/3600.0:.3f}h snapshot -> {milestone_dir}",
        flush=True,
    )
    return milestone_dir, True


def _parse_milestones_arg(raw: str | None, has_hours: bool) -> list[float]:
    if raw is None:
        raw = DEFAULT_24H_MILESTONES if has_hours else ""
    clean = raw.strip().lower()
    if not clean or clean == "none":
        return []
    vals = []
    for tok in clean.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.endswith("h"):
            tok = tok[:-1]
        vals.append(float(tok))
    return sorted(set(vals))


def _save_session_state(
    state_path: Path,
    cumulative_train_sec: float,
    completed_game_milestones: dict[str, list[str]],
    eval_rows: list[dict],
    trainers: dict[str, LeagueGameTrainer],
):
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cumulative_train_sec": round(cumulative_train_sec, 3),
        "completed_game_milestones": completed_game_milestones,
        "eval_rows": eval_rows,
        "games": {g: t.snapshot_metadata() for g, t in trainers.items()},
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(state_path, json.dumps(payload, indent=2, ensure_ascii=False))


def run_training_for_game(
    game_name: str,
    generations: int = 4,
    games_per_gen: int = 16,
    epochs_per_gen: int = 4,
    max_hours: float | None = None,
    resume: bool = False,
    warm_start: bool = True,
    seed: int = 42,
    output_dir: str | Path = "runs/league_rl",
    weights_dir: str | Path | None = None,
    mcts_sims: int | None = None,
):
    """Backward-compatible single-game training entrypoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    trainer = LeagueGameTrainer(
        game_name=game_name,
        device=device,
        output_dir=Path(output_dir),
        weights_dir=Path(weights_dir) if weights_dir is not None else None,
        games_per_gen=games_per_gen,
        epochs_per_gen=epochs_per_gen,
        mcts_sims=mcts_sims,
        resume=resume,
        warm_start=warm_start,
        seed=seed,
    )
    print(f"\n=== League Self-Play RL [{game_name}] on {device} ===", flush=True)
    target_sec = max_hours * 3600.0 if max_hours is not None else None
    elapsed = 0.0
    ran = 0
    while True:
        if target_sec is not None:
            if elapsed >= target_sec and ran >= 1:
                break
            trainer.set_lr_progress(elapsed / max(1.0, target_sec))
        elif ran >= generations:
            break
        res = trainer.run_one_generation(periodic_arena_every=5 if target_sec is not None else 1, cumulative_train_sec=elapsed)
        elapsed += res["gen_sec"]
        ran += 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="League Self-Play RL Trainer for AlphaZero ResNet & SOTA NNUE")
    parser.add_argument("--game", choices=["tic_tac_toe", "gomoku", "xiangqi", "all"], default="all")
    parser.add_argument("--generations", type=int, default=4, help="Number of RL generations per game (when --hours is omitted)")
    parser.add_argument("--games-per-gen", type=int, default=16, help="Self-play & cross-engine games per generation")
    parser.add_argument("--epochs", type=int, default=4, help="GPU training epochs per generation")
    parser.add_argument(
        "--hours",
        "--hours-per-game",
        dest="hours",
        type=float,
        default=None,
        help="Dedicated 100%%-GPU training hours per major game, stepped across milestones",
    )
    parser.add_argument(
        "--milestones",
        default=None,
        help="Comma-separated per-game hour milestones to freeze & evaluate (default '0,0.5,1,2,3,6,12,24' with --hours; 'none' disables)",
    )
    parser.add_argument(
        "--ttt-cap-minutes",
        type=float,
        default=15.0,
        help="Max dedicated training minutes for 3x3 Tic-Tac-Toe in multi-game --hours mode (default: 15.0)",
    )
    parser.add_argument("--mcts-sims", type=int, default=None, help="Optional override for self-play MCTS simulations")
    parser.add_argument("--output-dir", default="runs/league_rl", help="Directory for milestones, logs, and Elo tables")
    parser.add_argument("--weights-dir", default=None, help="Optional custom directory for active weights (default: src/neural/weights)")
    parser.add_argument("--gauntlet-games", type=int, default=2, help="Side-balanced games per anchor in live milestone Elo check")
    parser.add_argument("--hof-every", type=int, default=5, help="Save generation checkpoint pair into hof/ every N generations (default: 5; set 1 or 2 for denser curves)")
    parser.add_argument("--hof-max-keep", type=int, default=0, help="Max generation checkpoints kept per game in hof/ (default: 0 = keep ALL generations without pruning)")
    parser.add_argument("--skip-milestone-eval", action="store_true", help="Freeze milestone snapshots without running live Elo gauntlet")
    parser.add_argument("--resume", action="store_true", help="Resume from existing weights & session_state.json")
    parser.add_argument("--tabula-rasa", action="store_true", help="Disable Gen-1 tactical warm-start")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    games = ["tic_tac_toe", "gomoku", "xiangqi"] if args.game == "all" else [args.game]
    output_dir = Path(args.output_dir)
    if not args.resume and output_dir.exists():
        cleaned_any = False
        for sub_dir in ("checkpoints", "milestones"):
            p_sub = output_dir / sub_dir
            if p_sub.exists():
                shutil.rmtree(p_sub, ignore_errors=True)
                cleaned_any = True
        for stale_file in ("session_state.json", "milestones_summary.csv", "milestones_table.md", "cross_milestone_elo.md"):
            p_f = output_dir / stale_file
            if p_f.is_file():
                try:
                    p_f.unlink()
                    cleaned_any = True
                except OSError:
                    pass
        if cleaned_any:
            print(f"[Reset] Starting fresh session (cleared previous artifacts in {output_dir.resolve()})", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = Path(args.weights_dir) if args.weights_dir is not None else None
    state_path = output_dir / "session_state.json"

    prev_state = {}
    if args.resume and state_path.is_file():
        prev_state = json.loads(state_path.read_text(encoding="utf-8"))

    cumulative_train_sec = float(prev_state.get("cumulative_train_sec", 0.0)) if args.resume else 0.0
    prev_cgm = prev_state.get("completed_game_milestones", {}) if args.resume else {}
    legacy_cm = prev_state.get("completed_milestones", []) if args.resume else []
    completed_game_milestones: dict[str, list[str]] = {
        g: list(prev_cgm.get(g, legacy_cm)) for g in games
    }
    eval_rows: list[dict] = list(prev_state.get("eval_rows", [])) if args.resume else []
    restored_games: dict = prev_state.get("games", {}) if args.resume else {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    trainers: dict[str, LeagueGameTrainer] = {}
    for g in games:
        trainers[g] = LeagueGameTrainer(
            game_name=g,
            device=device,
            output_dir=output_dir,
            weights_dir=weights_dir,
            games_per_gen=args.games_per_gen,
            epochs_per_gen=args.epochs,
            mcts_sims=args.mcts_sims,
            resume=args.resume,
            warm_start=not args.tabula_rasa,
            seed=args.seed,
            restored_meta=restored_games.get(g),
            hof_every=args.hof_every,
            hof_max_keep=args.hof_max_keep,
        )

    milestones_raw = _parse_milestones_arg(args.milestones, has_hours=(args.hours is not None))
    game_target_sec: dict[str, float] = {}
    if args.hours is not None:
        req_sec = args.hours * 3600.0
        for g in games:
            if len(games) > 1 and g == "tic_tac_toe":
                game_target_sec[g] = min(req_sec, args.ttt_cap_minutes * 60.0)
            else:
                if args.resume and trainers[g].game_train_seconds >= req_sec - 1e-6:
                    game_target_sec[g] = trainers[g].game_train_seconds + req_sec
                else:
                    game_target_sec[g] = req_sec
        max_major_hours = max(sec / 3600.0 for sec in game_target_sec.values())
        active_milestones = [m for m in milestones_raw if m <= max_major_hours + 1e-6]
    else:
        active_milestones = milestones_raw

    print(f"\n=== League Self-Play RL Session on {device} ===", flush=True)
    print(f"Games: {games} | Output: {output_dir.resolve()}", flush=True)
    if args.hours is not None:
        budget_desc = ", ".join(
            f"{g}: {trainers[g].game_train_seconds/3600.0:.2f}h/{game_target_sec[g]/3600.0:.2f}h"
            for g in games
        )
        print(
            f"Mode: Milestone-Stepped Dedicated GPU Clock | Budgets: [{budget_desc}] | "
            f"Milestones: {[format_milestone_tag(m) for m in active_milestones]}",
            flush=True,
        )
    else:
        print(
            f"Mode: Generations ({args.generations}/game) | Milestones: {[format_milestone_tag(m) for m in active_milestones]}",
            flush=True,
        )

    # Track last evaluated milestone per game for consecutive calibration
    last_eval_dir_by_game: dict[str, Path] = {}
    last_row_by_game: dict[str, dict] = {}
    for g in games:
        g_done = completed_game_milestones.get(g, [])
        if g_done:
            last_tag = g_done[-1]
            cand_dir = output_dir / "milestones" / last_tag
            if cand_dir.is_dir():
                last_eval_dir_by_game[g] = cand_dir
                for r in reversed(eval_rows):
                    if r.get("milestone") == last_tag and r.get("game") == g:
                        last_row_by_game[g] = r
                        break

    def trigger_game_milestone(g: str, m_hours: float):
        tag = format_milestone_tag(m_hours)
        if tag in completed_game_milestones[g]:
            return
        m_dir, _ = freeze_game_milestone_snapshot(
            output_dir=output_dir,
            tag=tag,
            target_hours=m_hours,
            trainer=trainers[g],
        )
        # Training clock is paused while gauntlet evaluation runs
        if not args.skip_milestone_eval:
            ev_t0 = time.perf_counter()
            res = evaluate_single_milestone_gauntlet(
                milestone_dir=m_dir,
                games=[g],
                games_per_anchor=args.gauntlet_games,
                prev_rows_by_game={g: last_row_by_game[g]} if g in last_row_by_game else None,
                prev_milestone_dir=last_eval_dir_by_game.get(g),
                seed=7000 + len(completed_game_milestones[g]) * 500 + games.index(g) * 97,
            )
            eval_rows.extend(res["rows"])
            csv_p, md_p = write_milestone_reports(eval_rows, output_dir)
            if g in res["rows_by_game"]:
                last_eval_dir_by_game[g] = m_dir
                last_row_by_game[g] = res["rows_by_game"][g]
                r = res["rows_by_game"][g]
                ev_sec = time.perf_counter() - ev_t0
                print(
                    f">>> [Milestone {tag} | {g} Evaluated in {ev_sec:.1f}s] "
                    f"Dedicated={r['actual_train_hours']:.2f}h | AZ={r['az_elo']:.0f} / PVS={r['pvs_elo']:.0f}\n"
                    f"    Updated tables -> {csv_p} & {md_p}",
                    flush=True,
                )

        completed_game_milestones[g].append(tag)
        _save_session_state(state_path, cumulative_train_sec, completed_game_milestones, eval_rows, trainers)

    # Trigger 0h baseline milestone BEFORE Gen 1 for every game
    for m in active_milestones:
        if m <= 1e-12:
            for g in games:
                trigger_game_milestone(g, m)

    if args.hours is not None:
        has_ttt_phase = ("tic_tac_toe" in games) and (len(games) > 1)
        major_games = [g for g in games if not (has_ttt_phase and g == "tic_tac_toe")]

        # Phase 1: Finish 3x3 Tic-Tac-Toe upfront (e.g. 15m dedicated budget), then free buffers
        if has_ttt_phase:
            ttt = trainers["tic_tac_toe"]
            ttt_target = game_target_sec["tic_tac_toe"]
            if ttt.game_train_seconds < ttt_target - 1e-6:
                print(
                    f"\n=== [Phase 1/2] Running tic_tac_toe upfront for {ttt_target/60.0:.1f}m dedicated budget ===",
                    flush=True,
                )
                while ttt.game_train_seconds < ttt_target - 1e-6:
                    ttt.set_lr_progress(ttt.game_train_seconds / max(1.0, ttt_target))
                    res = ttt.run_one_generation(periodic_arena_every=5, cumulative_train_sec=cumulative_train_sec)
                    cumulative_train_sec += res["gen_sec"]
                    _save_session_state(state_path, cumulative_train_sec, completed_game_milestones, eval_rows, trainers)

                    t_hours = ttt.game_train_seconds / 3600.0
                    for m in active_milestones:
                        if 1e-12 < m <= (ttt_target / 3600.0) + 1e-9 and t_hours >= m - 1e-9:
                            trigger_game_milestone("tic_tac_toe", m)
            print(
                f">>> [Phase 1/2 Complete] tic_tac_toe finished ({ttt.game_train_seconds/60.0:.1f}m, Gen {ttt.gen}) — "
                f"freeing TTT buffers and switching to {major_games}.\n",
                flush=True,
            )
            ttt.az_buffer.clear()
            ttt.nnue_buffer.clear()

        # Phase 2: Alternate milestone-by-milestone across major games (e.g. gomoku -> xiangqi -> gomoku -> xiangqi)
        if major_games:
            max_major_hours = max(game_target_sec[g] / 3600.0 for g in major_games)
            stage_hours_list = sorted(set([m for m in active_milestones if m > 1e-12] + [round(max_major_hours, 6)]))
            print(
                f"=== [Phase 2/2] Alternating milestone-by-milestone across {major_games}: "
                f"{[format_milestone_tag(s) for s in stage_hours_list]} ===",
                flush=True,
            )

            for stage_h in stage_hours_list:
                stage_sec = stage_h * 3600.0
                print(f"\n--- [Phase 2 Stage -> {format_milestone_tag(stage_h)} dedicated GPU/game] ---", flush=True)
                if has_ttt_phase:
                    for m in active_milestones:
                        if 1e-12 < m <= stage_h + 1e-9:
                            trigger_game_milestone("tic_tac_toe", m)

                for g in major_games:
                    t = trainers[g]
                    eff_target = min(stage_sec, game_target_sec[g])
                    while t.game_train_seconds < eff_target - 1e-6:
                        t.set_lr_progress(t.game_train_seconds / max(1.0, game_target_sec[g]))
                        res = t.run_one_generation(periodic_arena_every=5, cumulative_train_sec=cumulative_train_sec)
                        cumulative_train_sec += res["gen_sec"]
                        _save_session_state(state_path, cumulative_train_sec, completed_game_milestones, eval_rows, trainers)

                        g_hours = t.game_train_seconds / 3600.0
                        for m in active_milestones:
                            if 1e-12 < m <= stage_h + 1e-9 and g_hours >= m - 1e-9:
                                trigger_game_milestone(g, m)

                    if any(abs(m - stage_h) <= 1e-6 for m in active_milestones):
                        if t.game_train_seconds >= eff_target - 1e-6:
                            trigger_game_milestone(g, stage_h)
    else:
        start_gens = {g: t.gen for g, t in trainers.items()}
        while not all((trainers[g].gen - start_gens[g]) >= args.generations for g in games):
            for g in games:
                t = trainers[g]
                if (t.gen - start_gens[g]) >= args.generations:
                    continue
                res = t.run_one_generation(periodic_arena_every=1, cumulative_train_sec=cumulative_train_sec)
                cumulative_train_sec += res["gen_sec"]
                _save_session_state(state_path, cumulative_train_sec, completed_game_milestones, eval_rows, trainers)

                g_hours = t.game_train_seconds / 3600.0
                for m in active_milestones:
                    if m > 1e-12 and g_hours >= m - 1e-9:
                        trigger_game_milestone(g, m)

    _save_session_state(state_path, cumulative_train_sec, completed_game_milestones, eval_rows, trainers)
    per_game_summary = ", ".join(f"{g}={trainers[g].game_train_seconds/3600.0:.3f}h" for g in games)
    print(f"\n=== Training Complete | Dedicated hours: {per_game_summary} (Total: {cumulative_train_sec/3600.0:.3f}h) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
