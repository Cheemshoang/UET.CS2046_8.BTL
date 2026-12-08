"""Decoupled 4-Stream Parallel Pure Neural RL Trainer (6h Wall-Clock = 24h Dedicated Compute).

Trains 4 completely isolated Pure Neural streams in parallel without cross-engine contamination:
  1. `gomoku_pvs_nnue`    : C++17 PVS + Pure NNUE (`eval_mode="pure_nnue"`, 0% heuristic leaf eval, CPU AVX2)
  2. `xiangqi_pvs_nnue`   : C++17 PVS + Pure NNUE (`eval_mode="pure_nnue"`, 0% heuristic leaf eval, CPU AVX2)
  3. `gomoku_mcts_resnet` : Gumbel MCTS + Pure ResNet (`pure_neural=True`, 0% heuristic prior/rollout, CUDA GPU)
  4. `xiangqi_mcts_resnet`: Gumbel MCTS + Pure ResNet (`pure_neural=True`, 0% heuristic prior/rollout, CUDA GPU)

Plus fast pre-flight Pure Neural training for 3x3 Tic-Tac-Toe (`ttt_pvs_nnue` & `ttt_mcts_resnet`).

Resource-lean architecture (fits comfortably under 14 GB total system RAM on 16 GB hosts):
  - Lightweight orchestrator NEVER imports `torch` (~25 MB RAM vs ~500 MB).
  - The 2 C++17 `pvs_nnue` workers run with `CUDA_VISIBLE_DEVICES=""` and `--device cpu` (avoiding ~1.05 GB
    of duplicate CUDA DLL contexts while sparse TorchNNUE EmbeddingBag updates take <0.35s/gen on AVX2 CPU).
  - The 2 `mcts_resnet` workers receive 100% exclusive access to the RTX 3060 GPU.
  - 100% generation version retention: EVERY generation (`gen_0000`, `gen_0001`, ...) saved permanently.
  - Dense 6h milestones: `0h, 0.25h, 0.5h, 1h, 1.5h, 2h, 2.5h, 3h, 3.5h, 4h, 4.5h, 5h, 5.5h, 6h`.
  - Full External Elo + Full 12-game Controlled Heuristic Ablation at EVERY milestone using persistent
    SHA-256 caching (`external_eval_cache.json`) under cross-process Windows-safe file locks.
"""

from __future__ import annotations

import os

# Cap BLAS/OpenMP thread fan-out BEFORE any worker imports torch
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
from array import array
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
import ctypes
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import pickle
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_6H_DENSE_MILESTONES = "0,0.25,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6"

MAJOR_STREAMS: tuple[tuple[str, str, str], ...] = (
    ("gomoku_pvs_nnue", "gomoku", "pvs_nnue"),
    ("xiangqi_pvs_nnue", "xiangqi", "pvs_nnue"),
    ("gomoku_mcts_resnet", "gomoku", "mcts_resnet"),
    ("xiangqi_mcts_resnet", "xiangqi", "mcts_resnet"),
)

STREAM_CONFIG_BY_ID: dict[str, tuple[str, str]] = {
    "gomoku_pvs_nnue": ("gomoku", "pvs_nnue"),
    "xiangqi_pvs_nnue": ("xiangqi", "pvs_nnue"),
    "gomoku_mcts_resnet": ("gomoku", "mcts_resnet"),
    "xiangqi_mcts_resnet": ("xiangqi", "mcts_resnet"),
    "ttt_pvs_nnue": ("tic_tac_toe", "pvs_nnue"),
    "ttt_mcts_resnet": ("tic_tac_toe", "mcts_resnet"),
}

XIANGQI_DIVERSE_OPENINGS: tuple[tuple[tuple[int, int, int, int], tuple[int, int, int, int]], ...] = (
    ((7, 1, 7, 4), (0, 1, 2, 2)),
    ((7, 7, 7, 4), (0, 7, 2, 6)),
    ((6, 4, 5, 4), (3, 4, 4, 4)),
    ((6, 2, 5, 2), (3, 6, 4, 6)),
    ((6, 6, 5, 6), (3, 2, 4, 2)),
    ((9, 2, 7, 4), (0, 7, 2, 6)),
    ((9, 6, 7, 4), (0, 1, 2, 2)),
    ((9, 1, 7, 2), (0, 1, 2, 2)),
    ((9, 7, 7, 6), (0, 7, 2, 6)),
    ((7, 1, 7, 4), (2, 7, 2, 4)),
    ((7, 7, 7, 4), (2, 1, 2, 4)),
    ((9, 1, 7, 2), (2, 1, 2, 4)),
)


# ---------------------------------------------------------------------------
# Pure-Stdlib Atomic File Helpers & Cross-Process File Lock (Zero Torch Import)
# ---------------------------------------------------------------------------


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


def _format_milestone_tag(hours: float) -> str:
    if abs(hours - round(hours)) < 1e-9:
        return f"{int(round(hours))}h"
    return f"{hours:g}h"


def _parse_milestones(raw: str) -> list[float]:
    vals = []
    for tok in raw.split(","):
        tok = tok.strip().lower()
        if not tok or tok == "none":
            continue
        if tok.endswith("h"):
            tok = tok[:-1]
        vals.append(float(tok))
    return sorted(set(vals))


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


def _weight_filename(game_name: str, engine_family: str) -> str:
    short = "ttt" if game_name == "tic_tac_toe" else game_name
    return f"nnue_{short}.nnue" if engine_family == "pvs_nnue" else f"resnet_{short}.pt"


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class CrossProcessFileLock:
    """Atomic cross-process lock using `O_CREAT | O_EXCL` with stale-PID recovery."""

    def __init__(self, lock_path: Path, poll_sec: float = 0.25, stale_sec: float = 1800.0):
        self.lock_path = Path(lock_path)
        self.poll_sec = poll_sec
        self.stale_sec = stale_sec
        self._acquired = False

    def __enter__(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, f"{os.getpid()}\n{time.time():.3f}\n".encode("utf-8"))
                finally:
                    os.close(fd)
                self._acquired = True
                return self
            except FileExistsError:
                try:
                    txt = self.lock_path.read_text(encoding="utf-8").splitlines()
                    owner_pid = int(txt[0].strip()) if txt else -1
                    created_ts = float(txt[1].strip()) if len(txt) > 1 else self.lock_path.stat().st_mtime
                    is_stale = (owner_pid > 0 and not _is_pid_alive(owner_pid)) or (
                        (time.time() - created_ts) > self.stale_sec
                    )
                    if is_stale:
                        self.lock_path.unlink(missing_ok=True)
                        continue
                except Exception:
                    pass
                time.sleep(self.poll_sec)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._acquired:
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._acquired = False


# ---------------------------------------------------------------------------
# Compact Symmetry Augmentation & RAM-Efficient Replay Buffer Encoding
# ---------------------------------------------------------------------------


def _pack_board_bytes(board: tuple[int, ...]) -> bytes:
    return bytes(int(v) + 16 for v in board)


def _unpack_board_tuple(raw: bytes) -> tuple[int, ...]:
    return tuple(b - 16 for b in raw)


def _iter_nnue_symmetries(game_name: str, state, y_val: float):
    from src.neural.nnue import extract_features, phase_bucket

    if game_name in ("tic_tac_toe", "gomoku"):
        size = 3 if game_name == "tic_tac_toe" else 15
        for sym in range(8):
            nb = [0] * (size * size)
            for idx, stone in enumerate(state.board):
                if stone:
                    r, c = divmod(idx, size)
                    nr, nc = _transform_rc(r, c, size, sym)
                    nb[nr * size + nc] = stone
            bt = tuple(nb)
            fu = array("H", extract_features(game_name, bt, state.to_move))
            ft = array("H", extract_features(game_name, bt, -state.to_move))
            bkt = phase_bucket(game_name, bt)
            yield (fu, ft, bkt, float(y_val))
    else:
        bt = state.board
        fu = array("H", extract_features("xiangqi", bt, state.to_move))
        ft = array("H", extract_features("xiangqi", bt, -state.to_move))
        bkt = phase_bucket("xiangqi", bt)
        yield (fu, ft, bkt, float(y_val))

        mir = [0] * 90
        for r in range(10):
            row_off = r * 9
            for c in range(9):
                mir[row_off + (8 - c)] = bt[row_off + c]
        mbt = tuple(mir)
        fu_m = array("H", extract_features("xiangqi", mbt, state.to_move))
        ft_m = array("H", extract_features("xiangqi", mbt, -state.to_move))
        yield (fu_m, ft_m, bkt, float(y_val))


def _iter_az_compact_symmetries(game_name: str, state, legal_moves: list, policy_pairs: list, y_val: float):
    from src.neural.resnet import move_to_action_id

    if game_name in ("tic_tac_toe", "gomoku"):
        size = 3 if game_name == "tic_tac_toe" else 15
        for sym in range(8):
            nb = [0] * (size * size)
            for idx, stone in enumerate(state.board):
                if stone:
                    r, c = divmod(idx, size)
                    nr, nc = _transform_rc(r, c, size, sym)
                    nb[nr * size + nc] = stone
            new_last = None
            if state.last_move is not None:
                new_last = _transform_rc(state.last_move[0], state.last_move[1], size, sym)
            legal_ids = array("H", (move_to_action_id(game_name, _transform_rc(m[0], m[1], size, sym), state.to_move) for m in legal_moves))
            p_ids = array("H")
            p_probs = array("f")
            for m, pr in policy_pairs:
                if pr > 1e-6:
                    p_ids.append(move_to_action_id(game_name, _transform_rc(m[0], m[1], size, sym), state.to_move))
                    p_probs.append(float(pr))
            yield (_pack_board_bytes(tuple(nb)), int(state.to_move), new_last, legal_ids, p_ids, p_probs, float(y_val))
    else:
        for mirror in (False, True):
            if not mirror:
                bt = state.board
                lm = state.last_move
                leg = legal_moves
                pol = policy_pairs
            else:
                mir = [0] * 90
                for r in range(10):
                    row_off = r * 9
                    for c in range(9):
                        mir[row_off + (8 - c)] = state.board[row_off + c]
                bt = tuple(mir)
                lm = (
                    (state.last_move[0], 8 - state.last_move[1], state.last_move[2], 8 - state.last_move[3])
                    if state.last_move is not None
                    else None
                )
                leg = [(m[0], 8 - m[1], m[2], 8 - m[3]) for m in legal_moves]
                pol = [((m[0], 8 - m[1], m[2], 8 - m[3]), pr) for m, pr in policy_pairs]

            legal_ids = array("H", (move_to_action_id("xiangqi", m, state.to_move) for m in leg))
            p_ids = array("H")
            p_probs = array("f")
            for m, pr in pol:
                if pr > 1e-6:
                    p_ids.append(move_to_action_id("xiangqi", m, state.to_move))
                    p_probs.append(float(pr))
            yield (_pack_board_bytes(bt), int(state.to_move), lm, legal_ids, p_ids, p_probs, float(y_val))


# ---------------------------------------------------------------------------
# Balanced Diverse Opening Generators (Zero-Blunder Exploration)
# ---------------------------------------------------------------------------


def _sample_balanced_start_state(game, rng: random.Random):
    st0 = game.initial_state()
    if game.name == "tic_tac_toe":
        return st0, 0
    if game.name == "gomoku":
        r1 = rng.randint(5, 9)
        c1 = rng.randint(5, 9)
        st1 = game.apply_move(st0, (r1, c1))
        cands2 = [
            (r, c)
            for r in range(max(3, r1 - 2), min(12, r1 + 3))
            for c in range(max(3, c1 - 2), min(12, c1 + 3))
            if (r, c) != (r1, c1)
        ]
        m2 = rng.choice(cands2)
        return game.apply_move(st1, m2), 2
    m1, m2 = rng.choice(XIANGQI_DIVERSE_OPENINGS)
    return game.apply_move(game.apply_move(st0, m1), m2), 2


_XQ_SIDE_NON_GEN_POOL: tuple[int, ...] = (2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7, 7, 7)
_XQ_PALACE_IDX: dict[int, tuple[int, ...]] = {
    1: tuple(r * 9 + c for r in (7, 8, 9) for c in (3, 4, 5)),
    -1: tuple(r * 9 + c for r in (0, 1, 2) for c in (3, 4, 5)),
}
_XQ_ADVISOR_IDX: dict[int, tuple[int, ...]] = {
    1: tuple(r * 9 + c for r, c in ((7, 3), (7, 5), (8, 4), (9, 3), (9, 5))),
    -1: tuple(r * 9 + c for r, c in ((0, 3), (0, 5), (1, 4), (2, 3), (2, 5))),
}
_XQ_ELEPHANT_IDX: dict[int, tuple[int, ...]] = {
    1: tuple(r * 9 + c for r, c in ((5, 2), (5, 6), (7, 0), (7, 4), (7, 8), (9, 2), (9, 6))),
    -1: tuple(r * 9 + c for r, c in ((0, 2), (0, 6), (2, 0), (2, 4), (2, 8), (4, 2), (4, 6))),
}
_XQ_SOLDIER_IDX: dict[int, tuple[int, ...]] = {
    1: tuple(
        [r * 9 + c for r in (5, 6) for c in (0, 2, 4, 6, 8)]
        + [r * 9 + c for r in range(0, 5) for c in range(9)]
    ),
    -1: tuple(
        [r * 9 + c for r in (3, 4) for c in (0, 2, 4, 6, 8)]
        + [r * 9 + c for r in range(5, 10) for c in range(9)]
    ),
}
_XQ_ALL_SQ_IDX: tuple[int, ...] = tuple(range(90))


def _sample_xiangqi_exploring_start(game, rng: random.Random):
    """100% rule-based, zero-heuristic Exploring Starts for Xiangqi RL.

    Mixes:
      - 55% full-board diverse openings (with 50% chance of +2 uniform random legal plies),
      - 25% uniform random piece-odds starts (1-2 non-General pieces removed uniformly -> breaks
            opening-square collinearity such as unmoved corner Rook/Horse confounders),
      - 20% uniform random endgame/late-midgame starts (both Generals sampled uniformly over all
            9 palace squares -> fills all 9 HalfKA king buckets and phase_bucket=2 endgames).
    """
    from src.contracts import State

    st_open, ply_open = _sample_balanced_start_state(game, rng)
    r_mode = rng.random()

    # Mode 1 (55%): Full-board balanced opening (+ optional 2 uniform random legal plies)
    if r_mode < 0.55:
        st, ply = st_open, ply_open
        if rng.random() < 0.50:
            for _ in range(2):
                leg = game.legal_moves(st)
                if not leg:
                    break
                st2 = game.apply_move(st, rng.choice(leg))
                if game.outcome(st2) is not None:
                    break
                st = st2
                ply += 1
        return st, ply, False

    # Mode 2 (25%): Uniform random piece-odds exploring start
    if r_mode < 0.80:
        for _ in range(16):
            b = list(st_open.board)
            drop_side = 1 if rng.random() < 0.5 else -1
            n_drop = 1 if rng.random() < 0.70 else 2
            own_non_gen = [i for i, p in enumerate(b) if p * drop_side > 0 and abs(p) != 1]
            if len(own_non_gen) < n_drop:
                continue
            for idx in rng.sample(own_non_gen, n_drop):
                b[idx] = 0
            if n_drop == 1 and rng.random() < 0.30:
                opp_non_gen = [i for i, p in enumerate(b) if p * (-drop_side) > 0 and abs(p) != 1]
                if opp_non_gen:
                    b[rng.choice(opp_non_gen)] = 0

            to_mv = 1 if rng.random() < 0.5 else -1
            bt = tuple(b)
            if game.is_in_check(bt, -to_mv) or game.is_in_check(bt, to_mv):
                continue
            z = game.compute_zobrist(bt, to_mv)
            cand_st = State(board=bt, to_move=to_mv, last_move=None, halfmove_clock=0, zobrist=z, history=(z,))
            if game.outcome(cand_st) is None and len(game.legal_moves(cand_st)) >= 2:
                return cand_st, 2, True
        return st_open, ply_open, False

    # Mode 3 (20%): Uniform random endgame / all-9-king-bucket exploring start (5..14 pieces)
    for _ in range(32):
        b = [0] * 90
        g_p1 = rng.choice(_XQ_PALACE_IDX[1])
        g_m1 = rng.choice(_XQ_PALACE_IDX[-1])
        b[g_p1] = 1
        b[g_m1] = -1

        n_p1 = rng.randint(2, 6)
        n_m1 = rng.randint(1, 6)
        pieces_to_place = [(1, k) for k in rng.sample(_XQ_SIDE_NON_GEN_POOL, n_p1)] + [
            (-1, k) for k in rng.sample(_XQ_SIDE_NON_GEN_POOL, n_m1)
        ]
        rng.shuffle(pieces_to_place)

        placed_ok = True
        for side, kind in pieces_to_place:
            if kind == 2:
                pool_sq = _XQ_ADVISOR_IDX[side]
            elif kind == 3:
                pool_sq = _XQ_ELEPHANT_IDX[side]
            elif kind == 7:
                pool_sq = _XQ_SOLDIER_IDX[side]
            else:
                pool_sq = _XQ_ALL_SQ_IDX
            empties = [sq for sq in pool_sq if b[sq] == 0]
            if not empties:
                placed_ok = False
                break
            b[rng.choice(empties)] = side * kind
        if not placed_ok:
            continue

        to_mv = 1 if rng.random() < 0.5 else -1
        bt = tuple(b)
        if game.is_in_check(bt, -to_mv) or game.is_in_check(bt, to_mv):
            continue
        z = game.compute_zobrist(bt, to_mv)
        cand_st = State(board=bt, to_move=to_mv, last_move=None, halfmove_clock=0, zobrist=z, history=(z,))
        if game.outcome(cand_st) is None and len(game.legal_moves(cand_st)) >= 2:
            return cand_st, 4, True

    return st_open, ply_open, False


def _select_clean_pvs_explore_move(candidates: list[dict], fallback_move, margin: float, temp: float, rng: random.Random):
    if not candidates:
        return fallback_move
    best_sc = max(float(c["score"]) for c in candidates)
    if best_sc >= 5e8 or best_sc <= -5e8:
        return fallback_move
    near = [c for c in candidates if float(c["score"]) >= best_sc - margin]
    if len(near) <= 1:
        return fallback_move
    weights = [math.exp(max(-15.0, (float(c["score"]) - best_sc) / max(1.0, temp))) for c in near]
    return rng.choices([c["move"] for c in near], weights=weights, k=1)[0]


def _select_clean_mcts_explore_move(policy_pairs: list[tuple], fallback_move, rng: random.Random):
    if not policy_pairs:
        return fallback_move
    max_p = max(pr for _, pr in policy_pairs)
    thresh = max(0.03, 0.25 * max_p)
    good = [(m, pr) for m, pr in policy_pairs if pr >= thresh]
    if len(good) <= 1:
        return fallback_move
    return rng.choices([m for m, _ in good], weights=[pr for _, pr in good], k=1)[0]


def rng_choice_int(rng: random.Random, seq: tuple[int, ...]) -> int:
    return seq[rng.randrange(len(seq))]


# ---------------------------------------------------------------------------
# Pure NNUE & Pure ResNet Episode Generators (100% Decoupled!)
# ---------------------------------------------------------------------------


def play_pure_nnue_episode(
    game,
    learner_bot,
    opp_bot,
    is_selfplay: bool,
    pvs_depth: int,
    opp_depth: int,
    explore_plies: int,
    rng: random.Random,
    use_exploring_starts: bool = False,
    boost_prob_override: float | None = None,
):
    from src.strategies.mcts import MCTSAgent

    if game.name == "xiangqi" and use_exploring_starts:
        state, ply, is_subgame = _sample_xiangqi_exploring_start(game, rng)
        eff_explore_plies = min(explore_plies, ply + 4) if is_subgame else explore_plies
    else:
        state, ply = _sample_balanced_start_state(game, rng)
        eff_explore_plies = explore_plies

    pure_scale = 400.0 if game.name == "xiangqi" else (3500.0 if game.name == "gomoku" else 300.0)
    max_plies = 9 if game.name == "tic_tac_toe" else (110 if game.name == "gomoku" else 220)
    explore_margin = 70.0 if game.name == "xiangqi" else (1200.0 if game.name == "gomoku" else 50.0)
    explore_temp = 35.0 if game.name == "xiangqi" else (600.0 if game.name == "gomoku" else 30.0)

    learner_side = 1 if rng.random() < 0.5 else -1
    boost_prob = (
        float(boost_prob_override)
        if boost_prob_override is not None
        else (0.30 if game.name == "xiangqi" else 0.25)
    )

    raw_steps: list[tuple[object, float | None]] = []

    while game.outcome(state) is None and ply < max_plies:
        legal = game.legal_moves(state)
        if not legal:
            break

        on_learner = is_selfplay or (state.to_move == learner_side)
        if on_learner:
            eff_d = (pvs_depth + 1) if (game.name != "tic_tac_toe" and ply >= 4 and rng.random() < boost_prob) else pvs_depth
            dec = learner_bot.select_move(state, legal, {"depth": eff_d, "timeout_seconds": 15.0}, rng)
            cands = dec.metrics.get("candidates") or []
            best_sc = max((float(c["score"]) for c in cands), default=0.0)
            if best_sc >= 5e8:
                search_v = 1.0
            elif best_sc <= -5e8:
                search_v = -1.0
            else:
                search_v = math.tanh(best_sc / pure_scale)
            raw_steps.append((state, search_v * state.to_move))

            if ply < eff_explore_plies:
                mv = _select_clean_pvs_explore_move(cands, dec.move, explore_margin, explore_temp, rng)
            else:
                mv = dec.move
        else:
            raw_steps.append((state, None))
            if isinstance(opp_bot, MCTSAgent):
                dec = opp_bot.select_move(state, legal, {"iterations": 24, "timeout_seconds": 15.0}, rng)
            else:
                dec = opp_bot.select_move(state, legal, {"depth": opp_depth, "timeout_seconds": 15.0}, rng)
            mv = dec.move

        state = game.apply_move(state, mv)
        ply += 1

    final_out = game.outcome(state)
    # TD(lambda=0.92) multi-step return anchored at exact terminal outcome (0.0 if truncated at max_plies,
    # eliminating truncated-episode self-hallucination and uniform outcome noise in early plies).
    lam = 0.92
    g_p1 = float(final_out) if final_out is not None else 0.0
    labeled_rev: list[tuple[object, float]] = []
    for st, sv_p1 in reversed(raw_steps):
        if sv_p1 is not None:
            g_p1 = (1.0 - lam) * sv_p1 + lam * g_p1
            y_stm = max(-1.0, min(1.0, g_p1 * st.to_move))
            labeled_rev.append((st, y_stm))
        elif final_out is not None:
            g_p1 = lam * g_p1
            y_stm = max(-1.0, min(1.0, g_p1 * st.to_move))
            labeled_rev.append((st, y_stm))
    labeled_rev.reverse()
    return labeled_rev, (int(final_out) if final_out is not None else 0)


# ---------------------------------------------------------------------------
# Torch-Free Multi-Process C++ Episode & Validation Workers (Zero Torch RAM!)
# ---------------------------------------------------------------------------

_EP_WORKER_GAMES: dict[str, object] = {}


def _init_ep_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _ep_worker_get_game(game_name: str):
    g = _EP_WORKER_GAMES.get(game_name)
    if g is None:
        from src.games.registry import create_game

        g = create_game(_game_spec(game_name))
        _EP_WORKER_GAMES[game_name] = g
    return g


def _run_pvs_episode_task(task: dict) -> tuple[list, int]:
    """Windows-spawn-safe torch-free C++17 PVS episode worker returning symmetry-encoded NNUE samples."""
    from src.neural.cpp_bridge import make_pure_nnue_pvs_agent
    from src.strategies.minimax import MinimaxAgent

    game_name = str(task["game_name"])
    game = _ep_worker_get_game(game_name)
    rng = random.Random(int(task["seed"]))
    learner = make_pure_nnue_pvs_agent(
        game,
        max_candidates=int(task["max_candidates"]),
        quiescence=True,
        nnue_weights=str(task["learner_weight"]),
    )

    opp_kind = str(task["opp_kind"])
    if opp_kind == "self":
        is_sp = True
        opp_bot = learner
    elif opp_kind == "past_nnue":
        is_sp = False
        opp_bot = make_pure_nnue_pvs_agent(
            game,
            max_candidates=int(task["max_candidates"]),
            quiescence=True,
            nnue_weights=str(task["opp_weight"]),
        )
    else:
        is_sp = False
        opp_d = int(task["opp_depth"])
        opp_bot = MinimaxAgent(
            game,
            max_candidates=int(task["opp_candidates"]),
            alpha_beta=True,
            pvs=bool(task["opp_pvs"]),
            quiescence=(opp_d >= 2 and game_name != "tic_tac_toe"),
            eval_mode="heuristic",
            use_cpp=True,
        )

    traj, out = play_pure_nnue_episode(
        game=game,
        learner_bot=learner,
        opp_bot=opp_bot,
        is_selfplay=is_sp,
        pvs_depth=int(task["pvs_depth"]),
        opp_depth=int(task["opp_depth"]),
        explore_plies=int(task["explore_plies"]),
        rng=rng,
        use_exploring_starts=bool(task.get("use_exploring_starts", False)),
        boost_prob_override=task.get("boost_prob"),
    )
    sym_samples = []
    for st, y_val in traj:
        for item in _iter_nnue_symmetries(game_name, st, y_val):
            sym_samples.append(item)
    return sym_samples, int(out)


def _run_guard_match_chunk(task: dict) -> tuple[float, int]:
    """Torch-free C++17 validation match chunk for parallel milestone champion gating."""
    from scripts.evaluate_milestones import play_balanced_series
    from src.neural.cpp_bridge import make_pure_nnue_pvs_agent

    game_name = str(task["game_name"])
    game = _ep_worker_get_game(game_name)
    cand_bot = make_pure_nnue_pvs_agent(
        game,
        max_candidates=int(task["max_candidates"]),
        quiescence=True,
        nnue_weights=str(task["cand_weight"]),
    )
    champ_bot = make_pure_nnue_pvs_agent(
        game,
        max_candidates=int(task["max_candidates"]),
        quiescence=True,
        nnue_weights=str(task["champ_weight"]),
    )
    lim = {"depth": int(task["depth"]), "timeout_seconds": 15.0}
    pts, ng, _ = play_balanced_series(
        game,
        cand_bot,
        lim,
        champ_bot,
        lim,
        games=int(task["games"]),
        seed=int(task["seed"]),
        max_plies_override=int(task["max_plies"]),
        opening_offset=int(task["opening_offset"]),
    )
    return float(pts), int(ng)


def play_pure_resnet_episode(
    game,
    learner_bot_explore,
    learner_bot_sharp,
    opp_bot,
    is_selfplay: bool,
    az_iters: int,
    opp_budget: dict,
    explore_plies: int,
    rng: random.Random,
    use_exploring_starts: bool = False,
):
    if game.name == "xiangqi" and use_exploring_starts and rng.random() < 0.35:
        state, ply, is_subgame = _sample_xiangqi_exploring_start(game, rng)
        eff_explore_plies = min(explore_plies, ply + 4) if is_subgame else explore_plies
    else:
        state, ply = _sample_balanced_start_state(game, rng)
        eff_explore_plies = explore_plies
    max_plies = 9 if game.name == "tic_tac_toe" else (110 if game.name == "gomoku" else 180)
    learner_side = 1 if rng.random() < 0.5 else -1

    steps = []
    while game.outcome(state) is None and ply < max_plies:
        legal = game.legal_moves(state)
        if not legal:
            break

        on_learner = is_selfplay or (state.to_move == learner_side)
        if on_learner:
            bot = learner_bot_explore if ply < eff_explore_plies else learner_bot_sharp
            dec = bot.select_move(state, legal, {"iterations": az_iters, "timeout_seconds": 25.0}, rng)
            pol_raw = dec.metrics.get("policy_target")
            if pol_raw:
                pol_pairs = [(tuple(item[0]), float(item[1])) for item in pol_raw]
            else:
                tot_v = max(1, sum(c["visits"] for c in dec.metrics["candidates"]))
                v_map = {tuple(c["move"]): c["visits"] / tot_v for c in dec.metrics["candidates"]}
                pol_pairs = [(m, v_map.get(m, 0.0)) for m in legal]
            best_c = max(dec.metrics["candidates"], key=lambda c: c["visits"])
            root_v = 2.0 * float(best_c["score"]) - 1.0
            steps.append((state, legal, pol_pairs, root_v))

            if ply < eff_explore_plies:
                mv = _select_clean_mcts_explore_move(pol_pairs, dec.move, rng)
            else:
                mv = dec.move
        else:
            dec = opp_bot.select_move(state, legal, opp_budget, rng)
            mv = dec.move

        state = game.apply_move(state, mv)
        ply += 1

    final_out = game.outcome(state)
    labeled = []
    if final_out is not None:
        z_p1 = float(final_out)
        for st, legal, pol_pairs, rv in steps:
            z_stm = z_p1 * st.to_move
            y = max(-1.0, min(1.0, 0.65 * z_stm + 0.35 * rv))
            labeled.append((st, legal, pol_pairs, y))
        return labeled, int(final_out)

    for st, legal, pol_pairs, rv in steps:
        y = max(-1.0, min(1.0, 0.70 * rv))
        labeled.append((st, legal, pol_pairs, y))
    return labeled, 0


# ---------------------------------------------------------------------------
# Mini-Window Training Steps (Anti-Overfitting, Exact Matched BatchNorm)
# ---------------------------------------------------------------------------


def train_nnue_mini_window(model, optimizer, buf: deque, num_samples: int, device, batch_size: int = 256, passes: int = 2, rng=None) -> float:
    import torch
    import torch.nn.functional as F

    if len(buf) == 0:
        return 0.0
    model.train()
    n = len(buf)
    k = min(n, max(batch_size, int(num_samples)))
    r = rng if rng is not None else random
    total_loss = 0.0
    batches = 0

    for _ in range(max(1, passes)):
        indices = r.sample(range(n), k) if k < n else list(range(n))
        if k == n:
            r.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch_ids = indices[start : start + batch_size]
            if len(batch_ids) < 2:
                continue
            us_flat, us_off = [], []
            th_flat, th_off = [], []
            bkts, ys = [], []
            for idx in batch_ids:
                fu, ft, bkt, y_val = buf[idx]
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


def train_resnet_mini_window(model, optimizer, buf: deque, num_samples: int, device, batch_size: int = 128, passes: int = 2, rng=None) -> tuple[float, float]:
    import torch
    import torch.nn.functional as F
    from src.contracts import State
    from src.neural.resnet import RESNET_SPECS, encode_state_planes

    if len(buf) == 0:
        return 0.0, 0.0
    model.train()
    in_ch, rows, cols, num_actions, _, _ = RESNET_SPECS[model.game_name]
    n = len(buf)
    k = min(n, max(batch_size, int(num_samples)))
    r = rng if rng is not None else random
    total_v = 0.0
    total_p = 0.0
    batches = 0

    for _ in range(max(1, passes)):
        indices = r.sample(range(n), k) if k < n else list(range(n))
        if k == n:
            r.shuffle(indices)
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
                b_bytes, to_move, last_move, legal_ids, pol_ids, pol_probs, y_val = buf[s_idx]
                st = State(_unpack_board_tuple(b_bytes), to_move, last_move)
                x_flat.append(encode_state_planes(model.game_name, st))
                for aid in legal_ids:
                    legal_mask[row_i, aid] = 0.0
                for aid, pr in zip(pol_ids, pol_probs):
                    pi_target[row_i, aid] += pr
                rsum = float(pi_target[row_i].sum().item())
                if rsum > 0:
                    pi_target[row_i] /= rsum
                v_target[row_i] = y_val

            x_t = torch.tensor(x_flat, dtype=torch.float32, device=device).view(b_len, in_ch, rows, cols)
            pi_t = pi_target.to(device)
            mask_t = legal_mask.to(device)
            v_t = v_target.to(device)

            optimizer.zero_grad()
            logits, v_pred = model(x_t)
            log_probs = F.log_softmax(logits + mask_t, dim=1)
            p_loss = -(pi_t * log_probs).sum(dim=1).mean()
            v_loss = F.mse_loss(v_pred, v_t)
            loss = v_loss + p_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()

            total_v += float(v_loss.item())
            total_p += float(p_loss.item())
            batches += 1

    model.eval()
    denom = max(1, batches)
    return total_v / denom, total_p / denom


# ---------------------------------------------------------------------------
# Decoupled Per-Stream Worker Class (Lazy-Loads Torch Only Inside Worker!)
# ---------------------------------------------------------------------------


def _atomic_torch_save(payload, target: Path, retries: int = 6):
    import torch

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


class DecoupledStreamTrainer:
    """Single isolated training stream (`pvs_nnue` OR `mcts_resnet`) for one game."""

    def __init__(
        self,
        stream_id: str,
        output_dir: Path,
        external_dir: Path,
        target_hours: float,
        milestones: list[float],
        eval_jobs: int = 1,
        games_per_anchor: int = 6,
        ablation_games: int = 12,
        resume: bool = False,
        seed: int = 42,
        device_str: str = "auto",
        episode_workers: int = 1,
    ):
        import torch
        from src.games.registry import create_game
        from src.neural.nnue import NNUEEvaluator
        from src.neural.nnue_torch import TorchNNUE
        from src.neural.resnet import AlphaZeroResNet

        torch.set_num_threads(2)

        if stream_id not in STREAM_CONFIG_BY_ID:
            raise ValueError(f"Unknown stream_id: {stream_id}")
        self.stream_id = stream_id
        self.game_name, self.engine_family = STREAM_CONFIG_BY_ID[stream_id]
        self.output_dir = Path(output_dir)
        self.external_dir = Path(external_dir)
        self.milestones_root = self.output_dir / "milestones"
        self.stream_dir = self.output_dir / "streams" / stream_id
        self.versions_dir = self.stream_dir / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.milestones_root.mkdir(parents=True, exist_ok=True)

        self.target_hours = float(target_hours)
        self.target_sec = self.target_hours * 3600.0
        self.milestones = sorted(set(milestones))
        self.eval_jobs = max(1, int(eval_jobs))
        self.games_per_anchor = int(games_per_anchor)
        self.ablation_games = int(ablation_games)
        self.resume = bool(resume)
        self.episode_workers = max(1, int(episode_workers))
        self._episode_pool: ProcessPoolExecutor | None = None
        self._gens_this_session = 0

        seed_offset = {
            "gomoku_pvs_nnue": 1001,
            "xiangqi_pvs_nnue": 2002,
            "gomoku_mcts_resnet": 3003,
            "xiangqi_mcts_resnet": 4004,
            "ttt_pvs_nnue": 5005,
            "ttt_mcts_resnet": 6006,
        }[stream_id]
        self.seed = int(seed) + seed_offset
        self.rng = random.Random(self.seed)
        torch.manual_seed(self.seed)

        if device_str == "cpu":
            self.device = torch.device("cpu")
        elif device_str == "cuda":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            # Default: CPU AVX2 for sparse NNUE (saves >500 MB RAM/process!), CUDA GPU for ResNet MCTS
            if self.engine_family == "pvs_nnue":
                self.device = torch.device("cpu")
            else:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.game = create_game(_game_spec(self.game_name))

        # Stream hyperparameters tuned for snappy cadence & strong self-play throughput
        if self.engine_family == "pvs_nnue":
            if self.game_name == "xiangqi":
                self.buf_cap = 400_000
                self.games_per_gen = 24 if self.episode_workers >= 4 else 16
                self.pvs_depth = 3
                self.boost_prob = 0.50 if self.episode_workers > 1 else 0.30
                self.max_candidates = 16 if self.episode_workers > 1 else 14
                self.explore_plies = 8
                self.use_exploring_starts = True
            elif self.game_name == "gomoku":
                self.buf_cap = 250_000 if self.episode_workers > 1 else 100_000
                self.games_per_gen = 16
                self.pvs_depth = 4
                self.boost_prob = 0.25
                self.max_candidates = 12 if self.episode_workers > 1 else 10
                self.explore_plies = 8
                self.use_exploring_starts = False
            else:
                self.buf_cap = 40_000
                self.games_per_gen = 16
                self.pvs_depth = 9
                self.boost_prob = 0.0
                self.max_candidates = 9
                self.explore_plies = 4
                self.use_exploring_starts = False
            self.lr_max, self.lr_min = 1.5e-3, 2.5e-4
            self.ema_decay = 0.985
        else:
            self.buf_cap = 40_000 if self.game_name == "tic_tac_toe" else 150_000
            self.games_per_gen = 16 if self.game_name == "tic_tac_toe" else 10
            self.az_iters = 36 if self.game_name == "tic_tac_toe" else 48
            self.gumbel_m = 8 if self.game_name != "xiangqi" else 12
            self.explore_plies = 4 if self.game_name == "tic_tac_toe" else 8
            self.lr_max, self.lr_min = 1.2e-3, 2.5e-4
            self.ema_decay = 0.0
            self.boost_prob = 0.0
            self.use_exploring_starts = (self.game_name == "xiangqi")

        self.buffer = deque(maxlen=self.buf_cap)
        self.state_path = self.stream_dir / "stream_state.json"
        self.trainer_pt_path = self.stream_dir / "trainer_state.pt"
        self.buffer_pkl_path = self.stream_dir / "replay_buffer.pkl"
        self.versions_csv_path = self.stream_dir / "versions_log.csv"
        self.milestone_csv_path = self.stream_dir / "milestone_external_elo.csv"

        ext = ".nnue" if self.engine_family == "pvs_nnue" else ".pt"
        self.best_weight_path = self.stream_dir / f"best{ext}"
        self.latest_weight_path = self.stream_dir / f"latest{ext}"
        self.gen0_weight_path = self.versions_dir / f"{'nnue' if self.engine_family == 'pvs_nnue' else 'resnet'}_gen_0000{ext}"

        self.gen = 0
        self.pure_train_seconds = 0.0
        self.total_positions = 0
        self.completed_milestones: list[str] = []
        self.last_loss_v = 0.0
        self.last_loss_p = 0.0

        if self.engine_family == "pvs_nnue":
            ev0 = NNUEEvaluator.create_initialized(self.game_name, seed=self.seed)
            self.model = TorchNNUE.from_evaluator(ev0).to(self.device)
            self.ema_model = copy.deepcopy(self.model).to(self.device)
            self.ema_model.eval()
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr_max, weight_decay=1e-4)
        else:
            self.model = AlphaZeroResNet(self.game_name).to(self.device)
            self.ema_model = None
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr_max, weight_decay=1e-4)

        if self.resume and self.state_path.is_file() and self.trainer_pt_path.is_file():
            self._load_checkpoint()
        else:
            self._save_initial_gen0()

    def _get_episode_pool(self) -> ProcessPoolExecutor:
        if self._episode_pool is None:
            self._episode_pool = ProcessPoolExecutor(
                max_workers=self.episode_workers,
                initializer=_init_ep_worker,
            )
        return self._episode_pool

    def _close_episode_pool(self) -> None:
        if self._episode_pool is not None:
            try:
                self._episode_pool.shutdown(wait=True, cancel_futures=False)
            except Exception:
                pass
            self._episode_pool = None

    def _update_nnue_ema(self) -> None:
        if self.ema_model is None or self.engine_family != "pvs_nnue":
            return
        import torch

        d = float(self.ema_decay)
        with torch.no_grad():
            for ep, p in zip(self.ema_model.parameters(), self.model.parameters()):
                ep.mul_(d).add_(p, alpha=1.0 - d)

    def _export_model_weights(self, dst: Path, use_ema: bool = True) -> None:
        if self.engine_family == "pvs_nnue":
            src_m = self.ema_model if (use_ema and self.ema_model is not None and self.gen > 0) else self.model
            src_m.export(dst)
        else:
            sd = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
            _atomic_torch_save({"model": sd, "game": self.game_name, "generation": self.gen}, dst)

    def _save_initial_gen0(self) -> None:
        from src.neural.nnue import clear_nnue_cache
        from src.neural.resnet import clear_resnet_cache

        self._export_model_weights(self.gen0_weight_path)
        _safe_copy2(self.gen0_weight_path, self.best_weight_path)
        _safe_copy2(self.gen0_weight_path, self.latest_weight_path)
        clear_nnue_cache()
        clear_resnet_cache()
        self._append_version_row(new_pos=0, loss_v=0.0, loss_p=0.0)
        self._save_checkpoint(save_buffer=False)

    def _save_checkpoint(self, save_buffer: bool = True) -> None:
        payload = {
            "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
        }
        if self.ema_model is not None:
            payload["ema_model"] = {k: v.detach().cpu() for k, v in self.ema_model.state_dict().items()}
        _atomic_torch_save(payload, self.trainer_pt_path)
        meta = {
            "stream_id": self.stream_id,
            "game": self.game_name,
            "engine_family": self.engine_family,
            "device": str(self.device),
            "generation": self.gen,
            "pure_train_seconds": round(self.pure_train_seconds, 3),
            "pure_train_hours": round(self.pure_train_seconds / 3600.0, 5),
            "total_positions": self.total_positions,
            "buffer_size": len(self.buffer),
            "completed_milestones": self.completed_milestones,
            "last_loss_v": round(self.last_loss_v, 5),
            "last_loss_p": round(self.last_loss_p, 5),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_text(self.state_path, json.dumps(meta, indent=2, ensure_ascii=False))
        if save_buffer and len(self.buffer) > 0:
            tmp = self.buffer_pkl_path.with_name(f".{self.buffer_pkl_path.name}.{os.getpid()}.tmp")
            try:
                with tmp.open("wb") as fh:
                    pickle.dump(list(self.buffer), fh, protocol=pickle.HIGHEST_PROTOCOL)
                _atomic_replace_with_retry(tmp, self.buffer_pkl_path)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass

    def _load_checkpoint(self) -> None:
        import torch

        meta = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.gen = int(meta.get("generation", 0))
        self.pure_train_seconds = float(meta.get("pure_train_seconds", 0.0))
        self.total_positions = int(meta.get("total_positions", 0))
        self.completed_milestones = list(meta.get("completed_milestones", []))
        self.last_loss_v = float(meta.get("last_loss_v", 0.0))
        self.last_loss_p = float(meta.get("last_loss_p", 0.0))

        ck = torch.load(self.trainer_pt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        if self.ema_model is not None:
            if "ema_model" in ck:
                self.ema_model.load_state_dict(ck["ema_model"])
            else:
                self.ema_model.load_state_dict(self.model.state_dict())
            self.ema_model.eval()
        if "optimizer" in ck:
            self.optimizer.load_state_dict(ck["optimizer"])
        if self.buffer_pkl_path.is_file():
            try:
                with self.buffer_pkl_path.open("rb") as fh:
                    items = pickle.load(fh)
                self.buffer = deque(items[-self.buf_cap :], maxlen=self.buf_cap)
            except Exception as exc:
                print(f"[{self.stream_id}] Warning: failed to reload replay_buffer.pkl: {exc}", flush=True)
        print(
            f"[{self.stream_id}] Resumed at Gen {self.gen} ({self.device}, ep_workers={self.episode_workers}) | "
            f"{self.pure_train_seconds/3600.0:.3f}h | buffer={len(self.buffer):,}/{self.buf_cap:,} | "
            f"completed_milestones={self.completed_milestones}",
            flush=True,
        )

    def _set_cosine_lr(self) -> float:
        progress = max(0.0, min(1.0, self.pure_train_seconds / max(1.0, self.target_sec)))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * progress))
        if self.resume and self.pure_train_seconds >= 3600.0:
            lr_max_eff = 7.5e-4 if self.engine_family == "pvs_nnue" else 6.0e-4
            lr_min_eff = 1.5e-4
            target_lr = lr_min_eff + (lr_max_eff - lr_min_eff) * cos_f
            warm_f = min(1.0, (self._gens_this_session + 1) / 20.0)
            lr = 2.5e-4 + (target_lr - 2.5e-4) * warm_f
        else:
            lr = self.lr_min + (self.lr_max - self.lr_min) * cos_f
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    def _append_version_row(self, new_pos: int, loss_v: float, loss_p: float) -> None:
        write_hdr = not self.versions_csv_path.is_file()
        lr = float(self.optimizer.param_groups[0]["lr"])
        row = {
            "generation": self.gen,
            "pure_train_sec": round(self.pure_train_seconds, 2),
            "pure_train_hours": round(self.pure_train_seconds / 3600.0, 5),
            "new_positions": new_pos,
            "total_positions": self.total_positions,
            "buffer_size": len(self.buffer),
            "loss_v": round(loss_v, 5),
            "loss_p": round(loss_p, 5),
            "lr": round(lr, 6),
        }
        with self.versions_csv_path.open("a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if write_hdr:
                w.writeheader()
            w.writerow(row)

    def _list_saved_versions(self) -> list[Path]:
        pat = "nnue_gen_*.nnue" if self.engine_family == "pvs_nnue" else "resnet_gen_*.pt"
        return sorted(self.versions_dir.glob(pat))

    def _build_pvs_actor(self, weight_path: Path, candidates: int | None = None):
        from src.neural.cpp_bridge import make_pure_nnue_pvs_agent

        return make_pure_nnue_pvs_agent(
            self.game,
            max_candidates=candidates if candidates is not None else self.max_candidates,
            quiescence=True,
            nnue_weights=str(weight_path),
        )

    def _build_mcts_actor(self, weight_path: Path, gumbel_scale: float):
        from src.strategies.mcts import MCTSAgent

        return MCTSAgent(
            self.game,
            c=1.5,
            rollout_policy="resnet",
            uct_variant="gumbel",
            weights_path=str(weight_path),
            gumbel_max_actions=self.gumbel_m,
            gumbel_scale=gumbel_scale,
            pure_neural=True,
        )

    def _pick_pvs_sparring_spec(self) -> tuple[int, int, bool]:
        if self.game_name == "tic_tac_toe":
            return rng_choice_int(self.rng, (2, 4, 9)), 9, False

        if self.gen <= 15:
            d = rng_choice_int(self.rng, (1, 1, 2))
        elif self.gen <= 45:
            d = rng_choice_int(self.rng, (2, 2, 3))
        elif self.game_name == "xiangqi" and self.episode_workers > 1:
            d = rng_choice_int(self.rng, (3, 4, 4))
        else:
            d = rng_choice_int(self.rng, (2, 3, 4 if self.game_name == "xiangqi" else 5))

        cand = self.max_candidates if self.game_name == "xiangqi" else 10
        return d, cand, True

    def _pick_pvs_sparring_opponent(self):
        from src.strategies.minimax import MinimaxAgent

        d, cand, use_pvs = self._pick_pvs_sparring_spec()
        opp = MinimaxAgent(
            self.game,
            max_candidates=cand,
            alpha_beta=True,
            pvs=use_pvs,
            quiescence=(d >= 2 and self.game_name != "tic_tac_toe"),
            eval_mode="heuristic",
            use_cpp=True,
        )
        return opp, d

    def _pick_mcts_sparring_opponent(self):
        from src.strategies.mcts import MCTSAgent

        is_xq = self.game_name == "xiangqi"
        if self.gen <= 8 or self.rng.random() < 0.4:
            opp = MCTSAgent(
                self.game,
                c=1.414,
                rollout_policy="random",
                uct_variant="standard",
                max_rollout_steps=16 if is_xq else 200,
            )
            return opp, {"iterations": 48, "timeout_seconds": 15.0}
        opp = MCTSAgent(
            self.game,
            c=1.414,
            rollout_policy="heuristic",
            uct_variant="progressive_bias",
            max_rollout_steps=10 if is_xq else 200,
        )
        return opp, {"iterations": 48, "timeout_seconds": 15.0}

    def run_one_generation(self) -> dict:
        from src.neural.nnue import clear_nnue_cache
        from src.neural.resnet import clear_resnet_cache

        self.gen += 1
        t0 = time.perf_counter()
        lr = self._set_cosine_lr()
        self._gens_this_session += 1

        saved_versions = self._list_saved_versions()
        new_positions = 0

        if self.engine_family == "pvs_nnue":
            prev_ver = self.versions_dir / f"nnue_gen_{self.gen - 1:04d}.nnue"
            actor_weight = prev_ver if prev_ver.is_file() else self.latest_weight_path
            mod_base = self.games_per_gen
            sp_cutoff = 12 if mod_base == 24 else 9
            hist_cutoff = 17 if mod_base == 24 else 12

            if self.episode_workers > 1:
                tasks = []
                for g_idx in range(self.games_per_gen):
                    r_mod = g_idx % mod_base
                    ep_seed = self.rng.randint(1, 2_000_000_000)
                    if r_mod < sp_cutoff:
                        opp_kind, opp_w, opp_d, opp_c, opp_pvs = "self", str(actor_weight), self.pvs_depth, self.max_candidates, True
                    elif r_mod < hist_cutoff and len(saved_versions) > 1:
                        pick = self.rng.choice(saved_versions[-min(48, len(saved_versions)) :])
                        opp_kind, opp_w, opp_d, opp_c, opp_pvs = "past_nnue", str(pick), self.pvs_depth, self.max_candidates, True
                    else:
                        opp_d, opp_c, opp_pvs = self._pick_pvs_sparring_spec()
                        opp_kind, opp_w = "heur_pvs", ""
                    tasks.append(
                        {
                            "game_name": self.game_name,
                            "learner_weight": str(actor_weight),
                            "max_candidates": self.max_candidates,
                            "pvs_depth": self.pvs_depth,
                            "opp_kind": opp_kind,
                            "opp_weight": opp_w,
                            "opp_depth": opp_d,
                            "opp_candidates": opp_c,
                            "opp_pvs": opp_pvs,
                            "explore_plies": self.explore_plies,
                            "use_exploring_starts": self.use_exploring_starts,
                            "boost_prob": self.boost_prob,
                            "seed": ep_seed,
                        }
                    )
                pool = self._get_episode_pool()
                for sym_samples, _ in pool.map(_run_pvs_episode_task, tasks):
                    for item in sym_samples:
                        self.buffer.append(item)
                        new_positions += 1
            else:
                learner = self._build_pvs_actor(actor_weight)
                for g_idx in range(self.games_per_gen):
                    r_mod = g_idx % mod_base
                    if r_mod < sp_cutoff:
                        is_sp, opp_bot, opp_d = True, learner, self.pvs_depth
                    elif r_mod < hist_cutoff and len(saved_versions) > 1:
                        pick = self.rng.choice(saved_versions[-min(48, len(saved_versions)) :])
                        is_sp, opp_bot, opp_d = False, self._build_pvs_actor(pick), self.pvs_depth
                    else:
                        opp_bot, opp_d = self._pick_pvs_sparring_opponent()
                        is_sp = False

                    traj, _ = play_pure_nnue_episode(
                        game=self.game,
                        learner_bot=learner,
                        opp_bot=opp_bot,
                        is_selfplay=is_sp,
                        pvs_depth=self.pvs_depth,
                        opp_depth=opp_d,
                        explore_plies=self.explore_plies,
                        rng=self.rng,
                        use_exploring_starts=self.use_exploring_starts,
                        boost_prob_override=self.boost_prob,
                    )
                    for st, y_val in traj:
                        for item in _iter_nnue_symmetries(self.game_name, st, y_val):
                            self.buffer.append(item)
                            new_positions += 1

            self.total_positions += new_positions
            min_win = 8192 if self.buf_cap >= 200_000 else 4096
            win_size = min(len(self.buffer), max(min_win, 6 * new_positions))
            loss_v = train_nnue_mini_window(
                self.model, self.optimizer, self.buffer, win_size, self.device, batch_size=256, passes=2, rng=self.rng
            )
            self._update_nnue_ema()
            loss_p = 0.0

            # Save EVERY generation permanently (100% version retention) & advance smooth EMA actor
            ver_path = self.versions_dir / f"nnue_gen_{self.gen:04d}.nnue"
            self._export_model_weights(ver_path, use_ema=True)
            _safe_copy2(ver_path, self.latest_weight_path)
            _safe_copy2(ver_path, self.best_weight_path)
            clear_nnue_cache()
        else:
            learner_exp = self._build_mcts_actor(self.best_weight_path, gumbel_scale=1.0)
            learner_shp = self._build_mcts_actor(self.best_weight_path, gumbel_scale=0.20)
            for g_idx in range(self.games_per_gen):
                r_mod = g_idx % 10
                if r_mod < 6:
                    is_sp, opp_bot, opp_bud = True, learner_shp, {"iterations": self.az_iters, "timeout_seconds": 25.0}
                elif r_mod < 8 and len(saved_versions) > 1:
                    pick = self.rng.choice(saved_versions[-min(32, len(saved_versions)) :])
                    is_sp = False
                    opp_bot = self._build_mcts_actor(pick, gumbel_scale=0.25)
                    opp_bud = {"iterations": self.az_iters, "timeout_seconds": 25.0}
                else:
                    opp_bot, opp_bud = self._pick_mcts_sparring_opponent()
                    is_sp = False

                traj, _ = play_pure_resnet_episode(
                    game=self.game,
                    learner_bot_explore=learner_exp,
                    learner_bot_sharp=learner_shp,
                    opp_bot=opp_bot,
                    is_selfplay=is_sp,
                    az_iters=self.az_iters,
                    opp_budget=opp_bud,
                    explore_plies=self.explore_plies,
                    rng=self.rng,
                    use_exploring_starts=self.use_exploring_starts,
                )
                for st, legal, pol_pairs, y_val in traj:
                    for item in _iter_az_compact_symmetries(self.game_name, st, legal, pol_pairs, y_val):
                        self.buffer.append(item)
                        new_positions += 1

            self.total_positions += new_positions
            win_size = min(len(self.buffer), max(3072, 6 * new_positions))
            loss_v, loss_p = train_resnet_mini_window(
                self.model, self.optimizer, self.buffer, win_size, self.device, batch_size=128, passes=2, rng=self.rng
            )

            # Save EVERY generation permanently (100% version retention) & continuously advance actor
            ver_path = self.versions_dir / f"resnet_gen_{self.gen:04d}.pt"
            self._export_model_weights(ver_path)
            _safe_copy2(ver_path, self.latest_weight_path)
            _safe_copy2(ver_path, self.best_weight_path)
            clear_resnet_cache()

        gen_sec = time.perf_counter() - t0
        self.pure_train_seconds += gen_sec
        self.last_loss_v = loss_v
        self.last_loss_p = loss_p

        self._append_version_row(new_positions, loss_v, loss_p)
        self._save_checkpoint(save_buffer=(self.gen % 5 == 0))

        loss_str = f"nnue={loss_v:.4f}" if self.engine_family == "pvs_nnue" else f"v={loss_v:.4f}, p={loss_p:.4f}"
        print(
            f"[{self.stream_id:19s} | Gen {self.gen:04d} | {self.pure_train_seconds/3600.0:5.2f}h | {gen_sec:5.1f}s] "
            f"+{new_positions} pos (buf={len(self.buffer):,}, tot={self.total_positions:,}) | "
            f"{loss_str} | lr={lr:.1e}",
            flush=True,
        )
        return {"gen_sec": gen_sec}

    def _find_champion_milestone(self) -> tuple[str, Path]:
        """Return `(champion_tag, champion_weight_path)` for monotonic milestone gating across all 4 streams."""
        w_name = _weight_filename(self.game_name, self.engine_family)
        fallback_tag = self.completed_milestones[-1]
        fallback_w = self.milestones_root / fallback_tag / w_name

        if self.milestone_csv_path.is_file():
            best_score = -1e18
            best_tag = fallback_tag
            best_w = fallback_w
            try:
                with self.milestone_csv_path.open("r", encoding="utf-8", newline="") as fh:
                    for r in csv.DictReader(fh):
                        tag = (r.get("milestone") or "").strip()
                        if not tag or tag == "0h":
                            continue
                        w_p = self.milestones_root / tag / w_name
                        if not w_p.is_file():
                            continue
                        ext_raw = (r.get("external_elo") or "").strip()
                        if not ext_raw:
                            continue
                        ext_elo = float(ext_raw)
                        h2h_raw = (r.get("vs_heur_ablation_pct") or "").strip()
                        h2h_pct = float(h2h_raw) if h2h_raw else 0.0
                        comb = ext_elo + 2.5 * h2h_pct
                        if comb >= best_score:
                            best_score = comb
                            best_tag = tag
                            best_w = w_p
                return best_tag, best_w
            except Exception:
                pass
        return fallback_tag, fallback_w

    def _select_milestone_candidate_with_guard(self, m_hours: float) -> Path:
        """Champion monotonic guard at milestone boundary using official evaluation depth on disjoint seed."""
        if abs(m_hours) < 1e-9 or not self.completed_milestones:
            return self.gen0_weight_path if abs(m_hours) < 1e-9 else self.latest_weight_path

        prev_tag, prev_w = self._find_champion_milestone()
        if not prev_w.is_file() or self.game_name == "tic_tac_toe":
            return self.latest_weight_path

        from scripts.evaluate_milestones import play_balanced_series

        if self.engine_family == "pvs_nnue" and self.game_name in ("xiangqi", "gomoku"):
            cand_w = self.latest_weight_path
            is_xq = self.game_name == "xiangqi"
            val_games = 16 if is_xq else 12
            val_depth = 4
            val_cand = 16 if is_xq else 12
            val_max_plies = 90 if is_xq else 80
            base_seed = 88000 + self.gen * 31
            if self.episode_workers > 1:
                n_chunks = min(self.episode_workers, 4 if is_xq else 2)
                per_chunk = val_games // n_chunks
                rem = val_games % n_chunks
                tasks = []
                off = 0
                for ci in range(n_chunks):
                    g_cnt = per_chunk + (1 if ci < rem else 0)
                    if g_cnt <= 0:
                        continue
                    tasks.append(
                        {
                            "game_name": self.game_name,
                            "cand_weight": str(cand_w),
                            "champ_weight": str(prev_w),
                            "max_candidates": val_cand,
                            "depth": val_depth,
                            "max_plies": val_max_plies,
                            "games": g_cnt,
                            "seed": base_seed + ci * 1009,
                            "opening_offset": off,
                        }
                    )
                    off += max(1, g_cnt // 2)
                pts, ng = 0.0, 0
                pool = self._get_episode_pool()
                for c_pts, c_ng in pool.map(_run_guard_match_chunk, tasks):
                    pts += c_pts
                    ng += c_ng
            else:
                cand_bot = self._build_pvs_actor(cand_w, candidates=val_cand)
                prev_bot = self._build_pvs_actor(prev_w, candidates=val_cand)
                lim = {"depth": val_depth, "timeout_seconds": 15.0}
                pts, ng, _ = play_balanced_series(
                    self.game,
                    cand_bot,
                    lim,
                    prev_bot,
                    lim,
                    games=val_games,
                    seed=base_seed,
                    max_plies_override=val_max_plies,
                )
            pct = 100.0 * pts / max(1, ng)
            print(
                f"  [{self.stream_id}] Champion guard (d={val_depth}, c={val_cand}) vs `{prev_tag}`: "
                f"{pts:.1f}/{ng} ({pct:.1f}%)",
                flush=True,
            )
            if prev_tag == "0h" or pts >= 0.5 * ng:
                return cand_w
            return prev_w

        if self.engine_family == "pvs_nnue":
            cand_bot = self._build_pvs_actor(self.best_weight_path)
            prev_bot = self._build_pvs_actor(prev_w)
            lim = {"depth": 3, "timeout_seconds": 15.0}
            max_p = 120 if self.game_name == "xiangqi" else 90
        else:
            cand_bot = self._build_mcts_actor(self.best_weight_path, gumbel_scale=0.08)
            prev_bot = self._build_mcts_actor(prev_w, gumbel_scale=0.08)
            lim = {"iterations": 32, "timeout_seconds": 20.0}
            max_p = 110 if self.game_name == "xiangqi" else 90

        pts, ng, _ = play_balanced_series(
            self.game,
            cand_bot,
            lim,
            prev_bot,
            lim,
            games=12,
            seed=77000 + self.gen * 19,
            max_plies_override=max_p,
        )
        pct = 100.0 * pts / max(1, ng)
        print(
            f"  [{self.stream_id}] Milestone guard vs `{prev_tag}`: {pts:.1f}/{ng} ({pct:.1f}%)",
            flush=True,
        )
        # Always promote if >= 50% (or if prev_tag was 0h untrained!)
        if prev_tag == "0h" or pts >= 0.5 * ng:
            return self.best_weight_path
        return prev_w

    def freeze_milestone_weight(self, m_hours: float, source_path: Path | None = None, use_guard: bool = False) -> tuple[str, Path, bool]:
        tag = _format_milestone_tag(m_hours)
        if source_path is not None:
            src = source_path
        elif abs(m_hours) < 1e-9:
            src = self.gen0_weight_path
        elif use_guard:
            src = self._select_milestone_candidate_with_guard(m_hours)
        else:
            src = self.best_weight_path
        w_name = _weight_filename(self.game_name, self.engine_family)

        with CrossProcessFileLock(self.output_dir / "milestones.lock"):
            m_dir = self.milestones_root / tag
            m_dir.mkdir(parents=True, exist_ok=True)
            dst = m_dir / w_name
            meta_path = m_dir / "milestone_meta.json"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            else:
                meta = {
                    "tag": tag,
                    "target_hours": round(float(m_hours), 6),
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "streams": {},
                }

            already = self.stream_id in meta.get("streams", {}) and dst.is_file()
            if not already:
                _safe_copy2(src, dst)
                meta.setdefault("streams", {})[self.stream_id] = {
                    "game": self.game_name,
                    "engine_family": self.engine_family,
                    "generation": 0 if abs(m_hours) < 1e-9 else self.gen,
                    "pure_train_seconds": 0.0 if abs(m_hours) < 1e-9 else round(self.pure_train_seconds, 2),
                    "pure_train_hours": 0.0 if abs(m_hours) < 1e-9 else round(self.pure_train_seconds / 3600.0, 5),
                    "total_positions": 0 if abs(m_hours) < 1e-9 else self.total_positions,
                    "weight_file": w_name,
                }
                meta["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
                _atomic_write_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False))
                print(
                    f">>> [{self.stream_id}] Froze immutable milestone `{tag}` "
                    f"(Gen {meta['streams'][self.stream_id]['generation']}, {meta['streams'][self.stream_id]['pure_train_hours']:.3f}h) -> {dst}",
                    flush=True,
                )
        return tag, m_dir, (not already)

    def evaluate_milestone_full_external_elo(self, tag: str) -> dict | None:
        self._close_episode_pool()
        t_eval = time.perf_counter()
        with CrossProcessFileLock(self.output_dir / "eval.lock"):
            print(
                f"\n=== [{self.stream_id}] Milestone `{tag}` reached — running FULL External Elo + Controlled Ablation (jobs={self.eval_jobs}) ===",
                flush=True,
            )
            cmd = [
                sys.executable,
                "-u",
                str(ROOT / "scripts" / "evaluate_external_elo.py"),
                "--pure-neural",
                "--milestones-dir",
                str(self.milestones_root),
                "--output-dir",
                str(self.output_dir),
                "--external-dir",
                str(self.external_dir),
                "--games",
                "all",
                "--games-per-anchor",
                str(self.games_per_anchor),
                "--ablation-games",
                str(self.ablation_games),
                "--jobs",
                str(self.eval_jobs),
            ]
            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            if self.engine_family == "pvs_nnue":
                env["CUDA_VISIBLE_DEVICES"] = ""
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=False)
            if proc.returncode != 0:
                print(
                    f"[{self.stream_id}] WARNING: External Elo evaluator exited with code {proc.returncode} on milestone `{tag}`",
                    flush=True,
                )
                return None

            return self._extract_and_log_milestone_external_row(tag, time.perf_counter() - t_eval)

    def _extract_and_log_milestone_external_row(self, tag: str, eval_sec: float) -> dict | None:
        csv_path = self.output_dir / "external_elo_summary.csv"
        if not csv_path.is_file():
            return None
        target_kind = "pvs" if self.engine_family == "pvs_nnue" else "az"
        heur_kind = "anchor_pvs_heur" if self.engine_family == "pvs_nnue" else "anchor_pb"
        matched = None
        heur_row = None
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("game") != self.game_name:
                    continue
                if r.get("kind") == heur_kind:
                    heur_row = r
                if r.get("kind") == target_kind and r.get("milestone") == tag:
                    matched = r
        if matched is None:
            return None

        vs_heur_pct = ""
        vs_heur_delta = ""
        cache_path = self.output_dir / "external_eval_cache.json"
        if cache_path.is_file():
            try:
                from scripts.evaluate_milestones import _file_sha256

                w_file = self.milestones_root / tag / _weight_filename(self.game_name, self.engine_family)
                w_sha = _file_sha256(w_file) if w_file.is_file() else ""
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
                pair_k = "pvs_vs_heur" if self.engine_family == "pvs_nnue" else "az_vs_pb"
                for ck_k, val in cache.get("abl", {}).items():
                    if (
                        isinstance(val, dict)
                        and val.get("game") == self.game_name
                        and val.get("pair_key") == pair_k
                        and ((w_sha and f"sha={w_sha}" in ck_k) or val.get("milestone") == tag)
                    ):
                        vs_heur_pct = str(val.get("score_pct", ""))
                        vs_heur_delta = str(val.get("delta_elo", ""))
                        break
            except Exception:
                pass

        rec = {
            "milestone": tag,
            "generation": 0 if tag == "0h" else self.gen,
            "pure_train_hours": 0.0 if tag == "0h" else round(self.pure_train_seconds / 3600.0, 4),
            "total_positions": 0 if tag == "0h" else self.total_positions,
            "external_elo": matched.get("external_elo", ""),
            "external_elo_ci95": matched.get("external_elo_ci95", ""),
            "external_score_pct": matched.get("external_score_pct", ""),
            "heur_baseline_external_elo": heur_row.get("external_elo", "") if heur_row else "",
            "vs_heur_ablation_pct": vs_heur_pct,
            "vs_heur_ablation_delta_elo": vs_heur_delta,
            "oracle_losses": matched.get("oracle_losses", ""),
            "avg_ms_per_move": matched.get("avg_ms_per_move", ""),
            "eval_wall_sec": round(eval_sec, 1),
        }
        write_hdr = not self.milestone_csv_path.is_file()
        with self.milestone_csv_path.open("a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rec.keys()))
            if write_hdr:
                w.writeheader()
            w.writerow(rec)
        print(
            f">>> [{self.stream_id} | MILESTONE {tag}] FULL External Elo = {rec['external_elo']} ± {rec['external_elo_ci95']} "
            f"({rec['external_score_pct']}%) | Heuristic Baseline = {rec['heur_baseline_external_elo']} | "
            f"H2H vs Heuristic = {rec['vs_heur_ablation_pct']}% ({rec['vs_heur_ablation_delta_elo']} Elo) "
            f"[eval {eval_sec:.1f}s, train clock paused]\n",
            flush=True,
        )
        return rec

    def run_worker_loop(self, max_generations: int | None = None, skip_eval: bool = False) -> None:
        print(
            f"\n=== Starting Pure Neural Worker [{self.stream_id}] ({self.game_name} / {self.engine_family}) on {self.device} ===",
            flush=True,
        )
        print(
            f"Target pure train: {self.target_hours:.2f}h | Milestones ({len(self.milestones)}): "
            f"{[_format_milestone_tag(m) for m in self.milestones]} | 100% version saving ON",
            flush=True,
        )

        for m_h in self.milestones:
            if abs(m_h) < 1e-9:
                tag = _format_milestone_tag(m_h)
                if tag not in self.completed_milestones:
                    self.freeze_milestone_weight(0.0, source_path=self.gen0_weight_path)
                    if not skip_eval:
                        self.evaluate_milestone_full_external_elo(tag)
                    self.completed_milestones.append(tag)
                    self._save_checkpoint(save_buffer=False)

        gens_run = 0
        try:
            while True:
                if max_generations is not None:
                    if gens_run >= max_generations:
                        break
                else:
                    if self.pure_train_seconds >= self.target_sec:
                        break

                self.run_one_generation()
                gens_run += 1

                for m_h in self.milestones:
                    if abs(m_h) < 1e-9:
                        continue
                    tag = _format_milestone_tag(m_h)
                    if tag in self.completed_milestones:
                        continue
                    if self.pure_train_seconds >= m_h * 3600.0 - 1e-6:
                        self._save_checkpoint(save_buffer=True)
                        self.freeze_milestone_weight(m_h, use_guard=(not skip_eval))
                        if not skip_eval:
                            self.evaluate_milestone_full_external_elo(tag)
                        self.completed_milestones.append(tag)
                        self._save_checkpoint(save_buffer=False)

            final_tag = _format_milestone_tag(self.target_hours)
            if any(abs(m - self.target_hours) < 1e-6 for m in self.milestones) and final_tag not in self.completed_milestones:
                self._save_checkpoint(save_buffer=True)
                self.freeze_milestone_weight(self.target_hours, use_guard=(not skip_eval))
                if not skip_eval:
                    self.evaluate_milestone_full_external_elo(final_tag)
                self.completed_milestones.append(final_tag)
                self._save_checkpoint(save_buffer=True)
        finally:
            self._close_episode_pool()

        print(
            f"\n=== Completed Worker [{self.stream_id}] | Gen {self.gen} | "
            f"{self.pure_train_seconds/3600.0:.3f}h pure train | {len(self._list_saved_versions())} versions saved ===",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Pre-flight TTT (3x3) + 0h Initialization & Lightweight Pure-Stdlib Orchestrator
# ---------------------------------------------------------------------------


def _run_init_0h_preflight(
    output_dir: Path,
    external_dir: Path,
    hours: float,
    milestones: list[float],
    eval_jobs: int,
    games_per_anchor: int,
    ablation_games: int,
    seed: int,
    skip_ttt: bool = False,
    skip_eval: bool = False,
) -> int:
    from scripts import evaluate_external_elo
    from src.analysis.verify_ttt import verify_policy_against_all_replies
    from src.neural.resnet import clear_resnet_cache

    print("\n=== Pre-Flight 0h Initialization & TTT (3x3) Pure Neural Setup ===", flush=True)

    if not skip_ttt:
        # 1a. TTT PVS + Pure NNUE (CPU AVX2)
        t_pvs = DecoupledStreamTrainer(
            stream_id="ttt_pvs_nnue",
            output_dir=output_dir,
            external_dir=external_dir,
            target_hours=0.25,
            milestones=[0.0, 0.25],
            eval_jobs=eval_jobs,
            games_per_anchor=games_per_anchor,
            ablation_games=ablation_games,
            resume=False,
            seed=seed,
            device_str="cpu",
        )
        t_pvs.freeze_milestone_weight(0.0, source_path=t_pvs.gen0_weight_path)
        t_pvs.completed_milestones.append("0h")
        for _ in range(4):
            t_pvs.run_one_generation()
        t_pvs.freeze_milestone_weight(0.25)
        t_pvs.completed_milestones.append("0.25h")
        t_pvs._save_checkpoint(save_buffer=True)

        # 1b. TTT MCTS + Pure ResNet (CUDA GPU) — train up to 28 gens, stop early as soon as 0 Oracle losses!
        t_az = DecoupledStreamTrainer(
            stream_id="ttt_mcts_resnet",
            output_dir=output_dir,
            external_dir=external_dir,
            target_hours=0.25,
            milestones=[0.0, 0.25],
            eval_jobs=eval_jobs,
            games_per_anchor=games_per_anchor,
            ablation_games=ablation_games,
            resume=False,
            seed=seed,
            device_str="cuda",
        )
        t_az.freeze_milestone_weight(0.0, source_path=t_az.gen0_weight_path)
        t_az.completed_milestones.append("0h")
        best_ttt_losses = 999
        best_ttt_path = t_az.best_weight_path
        for g_i in range(1, 29):
            t_az.run_one_generation()
            if g_i % 4 == 0:
                clear_resnet_cache()
                ver_bot = t_az._build_mcts_actor(t_az.best_weight_path, gumbel_scale=0.05)
                ver = verify_policy_against_all_replies(ver_bot, {"iterations": 48, "timeout_seconds": 15.0}, seed=42, game=t_az.game)
                losses = int(ver["total_terminal_losses"])
                print(f"  [ttt_mcts_resnet | Gen {g_i:02d}] Exhaustive Oracle Losses = {losses}", flush=True)
                if losses < best_ttt_losses:
                    best_ttt_losses = losses
                    best_ttt_path = t_az.versions_dir / f"resnet_gen_{g_i:04d}.pt"
                if losses == 0:
                    break
        t_az.freeze_milestone_weight(0.25, source_path=best_ttt_path)
        t_az.completed_milestones.append("0.25h")
        t_az._save_checkpoint(save_buffer=True)

    # 2. Initialize gen_0000 for all 4 major streams & freeze immutable 0h snapshots
    major_trainers: list[DecoupledStreamTrainer] = []
    for sid, _, fam in MAJOR_STREAMS:
        tr = DecoupledStreamTrainer(
            stream_id=sid,
            output_dir=output_dir,
            external_dir=external_dir,
            target_hours=hours,
            milestones=milestones,
            eval_jobs=eval_jobs,
            games_per_anchor=games_per_anchor,
            ablation_games=ablation_games,
            resume=False,
            seed=seed,
            device_str="cpu" if fam == "pvs_nnue" else "cuda",
        )
        tr.freeze_milestone_weight(0.0, source_path=tr.gen0_weight_path)
        major_trainers.append(tr)

    # 3. Full 0h External Elo + Controlled Ablation (uses SHA-256 cache for any preserved baselines!)
    if not skip_eval:
        print(f"\n=== Running Full 0h External Elo & Baseline Calibration (jobs={eval_jobs}) ===", flush=True)
        t_ev = time.perf_counter()
        rc = evaluate_external_elo.main(
            [
                "--pure-neural",
                "--milestones-dir",
                str(output_dir / "milestones"),
                "--output-dir",
                str(output_dir),
                "--external-dir",
                str(external_dir),
                "--games",
                "all",
                "--games-per-anchor",
                str(games_per_anchor),
                "--ablation-games",
                str(ablation_games),
                "--jobs",
                str(eval_jobs),
            ]
        )
        if rc != 0:
            print(f"ERROR: 0h Full External Elo evaluation failed with code {rc}", file=sys.stderr, flush=True)
            return rc
        ev_sec = time.perf_counter() - t_ev
        for tr in major_trainers:
            tr._extract_and_log_milestone_external_row("0h", ev_sec)
            if "0h" not in tr.completed_milestones:
                tr.completed_milestones.append("0h")
            tr._save_checkpoint(save_buffer=False)
    else:
        for tr in major_trainers:
            if "0h" not in tr.completed_milestones:
                tr.completed_milestones.append("0h")
            tr._save_checkpoint(save_buffer=False)

    print("\n=== Pre-Flight 0h Initialization Complete ===", flush=True)
    return 0


def _write_live_dashboard(output_dir: Path, pids: dict[str, int]) -> None:
    streams_info = {}
    for sid, _, _ in MAJOR_STREAMS:
        st_p = output_dir / "streams" / sid / "stream_state.json"
        if st_p.is_file():
            try:
                streams_info[sid] = json.loads(st_p.read_text(encoding="utf-8"))
            except Exception:
                pass
    dash = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "orchestrator_pid": os.getpid(),
        "worker_pids": pids,
        "streams": streams_info,
    }
    _atomic_write_text(output_dir / "live_status.json", json.dumps(dash, indent=2, ensure_ascii=False))


def _run_orchestrator(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    external_dir = Path(args.external_dir)
    milestones = _parse_milestones(args.milestones)

    if not args.resume and output_dir.exists():
        for sub in ("streams", "milestones"):
            p_sub = output_dir / sub
            if p_sub.exists():
                shutil.rmtree(p_sub, ignore_errors=True)
        stale = [
            "external_elo_summary.csv",
            "external_elo_table.md",
            "live_status.json",
            "eval.lock",
            "milestones.lock",
        ]
        if not args.keep_cache:
            stale.append("external_eval_cache.json")
        for f_name in stale:
            fp = output_dir / f_name
            if fp.is_file():
                try:
                    fp.unlink()
                except OSError:
                    pass
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.init_0h_only or (not args.resume) or not (output_dir / "milestones" / "0h").is_dir():
        rc = _run_init_0h_preflight(
            output_dir=output_dir,
            external_dir=external_dir,
            hours=args.hours,
            milestones=milestones,
            eval_jobs=args.eval_jobs,
            games_per_anchor=args.games_per_anchor,
            ablation_games=args.ablation_games,
            seed=args.seed,
            skip_ttt=args.skip_ttt,
            skip_eval=args.skip_eval,
        )
        if rc != 0 or args.init_0h_only:
            return rc

    raw_streams = str(getattr(args, "streams", "all")).strip().lower()
    if raw_streams == "all" or not raw_streams:
        active_streams = list(MAJOR_STREAMS)
    else:
        wanted = [s.strip() for s in raw_streams.split(",") if s.strip()]
        valid_ids = {s[0] for s in MAJOR_STREAMS}
        unknown = [s for s in wanted if s not in valid_ids]
        if unknown:
            raise ValueError(f"Unknown --streams entries: {unknown} (valid: {sorted(valid_ids)})")
        active_streams = [s for s in MAJOR_STREAMS if s[0] in wanted]

    print(
        f"\n=== Launching {len(active_streams)} Parallel Pure Neural Stream(s) "
        f"({args.hours:.2f}h pure training clock each, episode_workers={args.episode_workers}) ===",
        flush=True,
    )
    print(f"Active streams: {[s[0] for s in active_streams]}", flush=True)
    print(f"Milestones ({len(milestones)}): {[_format_milestone_tag(m) for m in milestones]}", flush=True)

    procs: dict[str, subprocess.Popen] = {}
    log_handles: dict[str, object] = {}
    worker_pids: dict[str, int] = {}

    try:
        for sid, _, fam in active_streams:
            s_dir = output_dir / "streams" / sid
            s_dir.mkdir(parents=True, exist_ok=True)
            log_path = s_dir / "train.log"
            fh = log_path.open("a", encoding="utf-8", buffering=1)
            log_handles[sid] = fh
            worker_dev = "cpu" if fam == "pvs_nnue" else "cuda"
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--worker-stream",
                sid,
                "--device",
                worker_dev,
                "--output-dir",
                str(output_dir),
                "--external-dir",
                str(external_dir),
                "--hours",
                str(args.hours),
                "--milestones",
                args.milestones,
                "--eval-jobs",
                str(args.eval_jobs),
                "--episode-workers",
                str(args.episode_workers),
                "--games-per-anchor",
                str(args.games_per_anchor),
                "--ablation-games",
                str(args.ablation_games),
                "--seed",
                str(args.seed),
                "--resume",
            ]
            if args.max_generations is not None:
                cmd.extend(["--max-generations", str(args.max_generations)])
            if args.skip_eval:
                cmd.append("--skip-eval")

            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = "2"
            env["MKL_NUM_THREADS"] = "2"
            env["OPENBLAS_NUM_THREADS"] = "2"
            if worker_dev == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
            p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
            procs[sid] = p
            worker_pids[sid] = p.pid
            print(
                f"  [LAUNCHED] {sid:20s} PID={p.pid} (device={worker_dev}, ep_workers={args.episode_workers}) | log={log_path}",
                flush=True,
            )

        _write_live_dashboard(output_dir, worker_pids)

        last_report = time.perf_counter()
        while True:
            alive = [sid for sid, p in procs.items() if p.poll() is None]
            _write_live_dashboard(output_dir, worker_pids)
            if not alive:
                break
            now = time.perf_counter()
            if now - last_report >= 60.0:
                parts = []
                for sid, _, _ in active_streams:
                    st_p = output_dir / "streams" / sid / "stream_state.json"
                    if st_p.is_file():
                        try:
                            m = json.loads(st_p.read_text(encoding="utf-8"))
                            parts.append(
                                f"{sid}:Gen{m['generation']}({m['pure_train_hours']:.2f}h,m={len(m['completed_milestones'])})"
                            )
                        except Exception:
                            parts.append(f"{sid}:running")
                print(f"[ORCHESTRATOR] {' | '.join(parts)}", flush=True)
                last_report = now
            time.sleep(5.0)

        for sid, p in procs.items():
            rc = p.wait()
            print(f"  [FINISHED] {sid:20s} exit_code={rc}", flush=True)

        failed_any = [sid for sid, p in procs.items() if p.returncode != 0]
        if not args.skip_eval:
            print("\n=== Final Synchronized Full External Elo Verification Sweep ===", flush=True)
            cmd_final = [
                sys.executable,
                "-u",
                str(ROOT / "scripts" / "evaluate_external_elo.py"),
                "--pure-neural",
                "--milestones-dir",
                str(output_dir / "milestones"),
                "--output-dir",
                str(output_dir),
                "--external-dir",
                str(external_dir),
                "--games",
                "all",
                "--games-per-anchor",
                str(args.games_per_anchor),
                "--ablation-games",
                str(args.ablation_games),
                "--jobs",
                str(max(2, args.eval_jobs)),
            ]
            subprocess.run(cmd_final, cwd=str(ROOT), capture_output=False)
        return 1 if failed_any else 0
    finally:
        for fh in log_handles.values():
            try:
                fh.close()
            except Exception:
                pass


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decoupled 4-Stream Parallel 6h Pure Neural RL Trainer")
    parser.add_argument("--output-dir", type=str, default="runs/pure_rl_6h")
    parser.add_argument("--external-dir", type=str, default="runs/external_engines")
    parser.add_argument("--hours", type=float, default=6.0, help="Pure training hours per parallel stream (default: 6.0)")
    parser.add_argument(
        "--milestones",
        type=str,
        default=DEFAULT_6H_DENSE_MILESTONES,
        help="Comma-separated dense milestone hours (default: 14 milestones over 6h)",
    )
    parser.add_argument("--eval-jobs", type=int, default=1, help="Parallel workers for live External Elo at milestones (default: 1)")
    parser.add_argument(
        "--streams",
        type=str,
        default="all",
        help="Comma-separated stream IDs to run (default: all 4 major streams, e.g. xiangqi_pvs_nnue)",
    )
    parser.add_argument(
        "--episode-workers",
        type=int,
        default=1,
        help="Torch-free parallel C++17 episode workers per pvs_nnue stream (default: 1)",
    )
    parser.add_argument("--games-per-anchor", type=int, default=6, help="Side-balanced games per external anchor")
    parser.add_argument("--ablation-games", type=int, default=12, help="Side-balanced games per heuristic ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume from saved stream checkpoints & replay buffers")
    parser.add_argument("--keep-cache", action="store_true", help="Preserve existing external_eval_cache.json on fresh start")
    parser.add_argument("--init-0h-only", action="store_true", help="Run TTT + 0h initialization & full 0h External Elo, then exit")
    parser.add_argument("--skip-ttt", action="store_true", help="Skip 3x3 TTT pre-flight step")
    parser.add_argument("--skip-eval", action="store_true", help="Skip External Elo evaluation (for fast unit tests)")
    parser.add_argument("--worker-stream", type=str, default=None, help="Internal worker mode for one stream_id")
    parser.add_argument("--max-generations", type=int, default=None, help="Optional cap on generations (for smoke tests)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.worker_stream:
        milestones = _parse_milestones(args.milestones)
        worker = DecoupledStreamTrainer(
            stream_id=args.worker_stream,
            output_dir=Path(args.output_dir),
            external_dir=Path(args.external_dir),
            target_hours=args.hours,
            milestones=milestones,
            eval_jobs=args.eval_jobs,
            games_per_anchor=args.games_per_anchor,
            ablation_games=args.ablation_games,
            resume=args.resume,
            seed=args.seed,
            device_str=args.device,
            episode_workers=args.episode_workers,
        )
        worker.run_worker_loop(max_generations=args.max_generations, skip_eval=args.skip_eval)
        return 0
    return _run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
