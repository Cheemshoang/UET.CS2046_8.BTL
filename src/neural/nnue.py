"""SOTA NNUE (Efficiently Updatable Neural Network) with Dual-Perspective Accumulator,
HalfKA (Xiangqi) / Ternary Line-Pattern Tuples (Gomoku), SCReLU, and Multi-Phase Heads.

Binary `.nnue` format is shared byte-for-byte between PyTorch training, pure-Python fallback,
and the C++17 native search engine (`cpp/engine.cpp`).
"""

from array import array
from functools import lru_cache
import math
import os
from pathlib import Path
import random
import struct
import time

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

# Game NNUE specifications: (num_features, h1, num_buckets)
NNUE_SPECS = {
    "tic_tac_toe": (18, 64, 1),
    "gomoku": (1422, 128, 3),   # 450 cell coords + 972 5-cell ternary line patterns
    "xiangqi": (11340, 128, 3), # 9 king palace slots * 14 piece types * 90 squares (HalfKA)
}

MAGIC = b"NNUE"
VERSION = 1


def atomic_write_bytes(target: Path | str, data: bytes, retries: int = 6) -> Path:
    """Atomically write binary payload via unique `.tmp` sibling + `os.replace` with Windows lock retry."""
    dst = Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        last_err = None
        for attempt in range(retries):
            try:
                os.replace(tmp, dst)
                return dst
            except (OSError, PermissionError) as exc:
                last_err = exc
                time.sleep(0.05 * (2 ** attempt))
        # Final fallback direct write after backoff if replace still contended
        with dst.open("wb") as f:
            f.write(data)
            f.flush()
        return dst
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def default_nnue_path(game_name: str) -> Path:
    short = "ttt" if game_name == "tic_tac_toe" else game_name
    return WEIGHTS_DIR / f"nnue_{short}.nnue"


@lru_cache(maxsize=4)
def _gomoku_windows(size: int = 15):
    """Precompute all 5-cell windows on the 15x15 board for incremental/sparse pattern extraction.

    Returns:
        windows: tuple of ((idx0, idx1, idx2, idx3, idx4), base_offset)
            where base_offset in {0, 243, 486, 729} encodes (is_diagonal * 2 + is_border) * 243.
        cell_to_windows: tuple of length 225 mapping each cell index to list of (win_id, pos_in_win).
    """
    windows = []
    cell_to_windows = [[] for _ in range(size * size)]
    directions = ((0, 1, 0), (1, 0, 0), (1, 1, 1), (1, -1, 1))
    for dr, dc, is_diag in directions:
        for r in range(size):
            for c in range(size):
                end_r = r + 4 * dr
                end_c = c + 4 * dc
                if not (0 <= end_r < size and 0 <= end_c < size):
                    continue
                cells = tuple((r + k * dr) * size + (c + k * dc) for k in range(5))
                # Check if either endpoint touches the board border along this line
                before_r, before_c = r - dr, c - dc
                after_r, after_c = end_r + dr, end_c + dc
                touches_border = int(
                    not (0 <= before_r < size and 0 <= before_c < size)
                    or not (0 <= after_r < size and 0 <= after_c < size)
                )
                group = (is_diag * 2 + touches_border) * 243
                win_id = len(windows)
                windows.append((cells, group))
                for pos, cell_idx in enumerate(cells):
                    cell_to_windows[cell_idx].append((win_id, pos))
    return tuple(windows), tuple(tuple(lst) for lst in cell_to_windows)


POW3 = (1, 3, 9, 27, 81)


def extract_features(game_name: str, board: tuple[int, ...], perspective: int) -> list[int]:
    """Extract sparse active feature indices (with multiplicity where applicable) for `perspective` (+1 or -1)."""
    if game_name == "tic_tac_toe":
        feats = []
        for idx, stone in enumerate(board):
            if stone != 0:
                rel = 0 if stone == perspective else 1
                feats.append(rel * 9 + idx)
        return feats

    if game_name == "gomoku":
        feats = []
        has_any = False
        for idx, stone in enumerate(board):
            if stone != 0:
                has_any = True
                rel = 0 if stone == perspective else 1
                feats.append(rel * 225 + idx)
        if not has_any:
            return feats
        windows, _ = _gomoku_windows(15)
        for cells, group in windows:
            s0 = board[cells[0]]
            s1 = board[cells[1]]
            s2 = board[cells[2]]
            s3 = board[cells[3]]
            s4 = board[cells[4]]
            if not (s0 or s1 or s2 or s3 or s4):
                continue
            c0 = 0 if s0 == 0 else (1 if s0 == perspective else 2)
            c1 = 0 if s1 == 0 else (1 if s1 == perspective else 2)
            c2 = 0 if s2 == 0 else (1 if s2 == perspective else 2)
            c3 = 0 if s3 == 0 else (1 if s3 == perspective else 2)
            c4 = 0 if s4 == 0 else (1 if s4 == perspective else 2)
            code = c0 + 3 * c1 + 9 * c2 + 27 * c3 + 81 * c4
            feats.append(450 + group + code)
        return feats

    if game_name == "xiangqi":
        # Find perspective's General in canonical orientation (own palace at rows 7..9, cols 3..5)
        king_target = perspective
        king_bucket = 4  # center palace fallback
        if perspective == 1:
            found = False
            for r in (9, 8, 7):
                base = r * 9
                for c in (4, 3, 5):
                    if board[base + c] == 1:
                        king_bucket = (r - 7) * 3 + (c - 3)
                        found = True
                        break
                if found:
                    break
            if not found:
                for idx, p in enumerate(board):
                    if p == 1:
                        king_bucket = idx % 9
                        break
        else:
            found = False
            for r in (0, 1, 2):
                base = r * 9
                for c in (4, 3, 5):
                    if board[base + c] == -1:
                        rel_r = 9 - r
                        rel_c = 8 - c
                        king_bucket = (rel_r - 7) * 3 + (rel_c - 3)
                        found = True
                        break
                if found:
                    break
            if not found:
                for idx, p in enumerate(board):
                    if p == -1:
                        king_bucket = (89 - idx) % 9
                        break

        feats = []
        king_base = king_bucket * 14
        for idx, p in enumerate(board):
            if p != 0:
                rel_sq = idx if perspective == 1 else (89 - idx)
                kind = abs(p) - 1
                is_enemy = 0 if (p * perspective > 0) else 1
                slot = is_enemy * 7 + kind
                feats.append((king_base + slot) * 90 + rel_sq)
        return feats

    raise ValueError(f"Unsupported game for NNUE: {game_name}")


def phase_bucket(game_name: str, board: tuple[int, ...]) -> int:
    if game_name == "tic_tac_toe":
        return 0
    if game_name == "gomoku":
        stones = 225 - board.count(0)
        if stones < 16:
            return 0
        if stones < 48:
            return 1
        return 2
    if game_name == "xiangqi":
        non_empty = 90 - board.count(0)
        if non_empty > 22:
            return 0
        if non_empty > 12:
            return 1
        return 2
    return 0


def _screlu_vec(vec: list[float]) -> list[float]:
    out = []
    for x in vec:
        if x <= 0.0:
            out.append(0.0)
        elif x >= 1.0:
            out.append(1.0)
        else:
            out.append(x * x)
    return out


class NNUEEvaluator:
    """Pure-Python / C-array NNUE evaluator matching the C++17 engine byte-for-byte."""

    def __init__(
        self,
        game_name: str,
        num_features: int,
        h1: int,
        num_buckets: int,
        w1: array,
        b1: list[float],
        heads: list[dict],
    ):
        self.game_name = game_name
        self.num_features = num_features
        self.h1 = h1
        self.num_buckets = num_buckets
        self.w1 = w1  # flat float32 array of length num_features * h1
        self.b1 = b1
        self.heads = heads

    @classmethod
    def create_initialized(cls, game_name: str, seed: int = 42) -> "NNUEEvaluator":
        num_features, h1, num_buckets = NNUE_SPECS[game_name]
        rng = random.Random(seed)
        s1 = 0.008
        w1 = array("f", (rng.gauss(0.0, s1) for _ in range(num_features * h1)))
        b1 = [0.1 for _ in range(h1)]
        heads = []
        in_dim = 2 * h1
        s2 = math.sqrt(2.0 / in_dim) * 0.5
        s3 = math.sqrt(2.0 / 32.0) * 0.5
        for _ in range(num_buckets):
            heads.append({
                "w2": [[rng.gauss(0.0, s2) for _ in range(in_dim)] for _ in range(32)],
                "b2": [0.05 for _ in range(32)],
                "w3": [[rng.gauss(0.0, s3) for _ in range(32)] for _ in range(32)],
                "b3": [0.05 for _ in range(32)],
                "w4": [rng.gauss(0.0, 0.1) for _ in range(32)],
                "b4": 0.0,
            })
        return cls(game_name, num_features, h1, num_buckets, w1, b1, heads)

    def save(self, path: Path | str | None = None) -> Path:
        target = Path(path) if path is not None else default_nnue_path(self.game_name)
        buf = bytearray()
        buf += struct.pack("<4s4i", MAGIC, VERSION, self.num_features, self.h1, self.num_buckets)
        w1_arr = self.w1 if isinstance(self.w1, array) and self.w1.typecode == "f" else array("f", self.w1)
        buf += w1_arr.tobytes()
        buf += array("f", self.b1).tobytes()
        for head in self.heads:
            w2_flat = [v for row in head["w2"] for v in row]
            w3_flat = [v for row in head["w3"] for v in row]
            buf += array("f", w2_flat).tobytes()
            buf += array("f", head["b2"]).tobytes()
            buf += array("f", w3_flat).tobytes()
            buf += array("f", head["b3"]).tobytes()
            buf += array("f", head["w4"]).tobytes()
            buf += struct.pack("<f", float(head["b4"]))
        return atomic_write_bytes(target, bytes(buf))

    @classmethod
    def load(cls, game_name: str, path: Path | str | None = None) -> "NNUEEvaluator":
        target = Path(path) if path is not None else default_nnue_path(game_name)
        if not target.is_file():
            return cls.create_initialized(game_name, seed=42)
        with target.open("rb") as f:
            header = f.read(20)
            magic, ver, num_features, h1, num_buckets = struct.unpack("<4s4i", header)
            if magic != MAGIC or ver != VERSION:
                raise ValueError(f"Invalid NNUE file header in {target}")
            w1 = array("f")
            w1.frombytes(f.read(num_features * h1 * 4))
            b1_arr = array("f")
            b1_arr.frombytes(f.read(h1 * 4))
            b1 = list(b1_arr)
            in_dim = 2 * h1
            heads = []
            for _ in range(num_buckets):
                w2_arr = array("f")
                w2_arr.frombytes(f.read(32 * in_dim * 4))
                b2_arr = array("f")
                b2_arr.frombytes(f.read(32 * 4))
                w3_arr = array("f")
                w3_arr.frombytes(f.read(32 * 32 * 4))
                b3_arr = array("f")
                b3_arr.frombytes(f.read(32 * 4))
                w4_arr = array("f")
                w4_arr.frombytes(f.read(32 * 4))
                (b4,) = struct.unpack("<f", f.read(4))
                w2_list = list(w2_arr)
                w3_list = list(w3_arr)
                heads.append({
                    "w2": [w2_list[r * in_dim : (r + 1) * in_dim] for r in range(32)],
                    "b2": list(b2_arr),
                    "w3": [w3_list[r * 32 : (r + 1) * 32] for r in range(32)],
                    "b3": list(b3_arr),
                    "w4": list(w4_arr),
                    "b4": float(b4),
                })
        return cls(game_name, num_features, h1, num_buckets, w1, b1, heads)

    def compute_accumulator(self, active_features: list[int]) -> list[float]:
        acc = list(self.b1)
        h1 = self.h1
        w1 = self.w1
        for feat in active_features:
            base = feat * h1
            for k in range(h1):
                acc[k] += w1[base + k]
        return acc

    def evaluate_from_accumulators(self, acc_us: list[float], acc_them: list[float], bucket: int) -> float:
        z0 = _screlu_vec(acc_us) + _screlu_vec(acc_them)
        head = self.heads[min(bucket, self.num_buckets - 1)]
        w2, b2 = head["w2"], head["b2"]
        h1_out = []
        for r in range(32):
            row = w2[r]
            s = b2[r] + sum(row[i] * z0[i] for i in range(len(z0)))
            if s <= 0.0:
                h1_out.append(0.0)
            elif s >= 1.0:
                h1_out.append(1.0)
            else:
                h1_out.append(s * s)

        w3, b3 = head["w3"], head["b3"]
        h2_out = []
        for r in range(32):
            row = w3[r]
            s = b3[r] + sum(row[i] * h1_out[i] for i in range(32))
            if s <= 0.0:
                h2_out.append(0.0)
            elif s >= 1.0:
                h2_out.append(1.0)
            else:
                h2_out.append(s * s)

        w4, b4 = head["w4"], head["b4"]
        raw = b4 + sum(w4[i] * h2_out[i] for i in range(32))
        return math.tanh(raw)

    def evaluate(self, state) -> float:
        """Return value in [-1.0, 1.0] from `state.to_move`'s perspective."""
        us = state.to_move
        feats_us = extract_features(self.game_name, state.board, us)
        feats_them = extract_features(self.game_name, state.board, -us)
        acc_us = self.compute_accumulator(feats_us)
        acc_them = self.compute_accumulator(feats_them)
        bkt = phase_bucket(self.game_name, state.board)
        return self.evaluate_from_accumulators(acc_us, acc_them, bkt)


_LOADED_NNUE: dict[tuple[str, str], NNUEEvaluator] = {}


def get_nnue(game_name: str, weights_path: str | None = None) -> NNUEEvaluator:
    key = (game_name, str(weights_path or ""))
    cached = _LOADED_NNUE.get(key)
    if cached is None:
        cached = NNUEEvaluator.load(game_name, weights_path)
        _LOADED_NNUE[key] = cached
    return cached


def clear_nnue_cache():
    _LOADED_NNUE.clear()
    try:
        from src.neural.cpp_bridge import cpp_clear_nnue_cache
        cpp_clear_nnue_cache()
    except Exception:
        pass
