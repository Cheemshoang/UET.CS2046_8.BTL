"""External Elo Calibration Benchmark against Official Third-Party Engines.

Evaluates internal engines (Classical Anchors + Gumbel+ResNet + C++17 PVS+NNUE
across training milestones) on an official global Elo scale:
  1. Gomoku (15x15 Freestyle): Official Gomocup tournament engines speaking
     the Gomocup Pipe Protocol (`rule 0` = Freestyle >=5), anchored to their
     published `gomocup.org/elo-ratings/` BayesElo ratings (`1150 .. 2217`).
  2. Xiangqi (9x10): Official Fairy-Stockfish 14 (`fairy_sf_14`) speaking UCI
     with `UCI_Variant=xiangqi` + `UCI_LimitStrength=true` + `UCI_Elo` ladder.
  3. Tic-Tac-Toe (3x3): Strongly solved game verified exhaustively against the
     Exact Minimax Game-Theoretic Oracle (`verify_policy_against_all_replies`).

Downloaded third-party binaries are stored strictly inside `--external-dir`
(default `runs/external_engines/`, gitignored).

Usage:
  python scripts/evaluate_external_elo.py --smoke-test
  python scripts/evaluate_external_elo.py --milestones-dir runs/league_rl_6h_final/milestones \
      --output-dir runs/league_rl_6h_final --games-per-anchor 6 --ext-movetime-ms 100 --jobs 6
"""

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import io
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_milestones import (
    _atomic_write_text,
    _build_anchors,
    _build_sota_bots,
    _file_sha256,
    discover_milestone_dirs,
    make_game,
    milestone_weight_paths,
    parse_milestone_hours,
    play_balanced_series,
)
from src.analysis.verify_ttt import verify_policy_against_all_replies
from src.contracts import Decision, State
from src.games.xiangqi import Xiangqi
from src.neural.nnue import clear_nnue_cache
from src.neural.resnet import clear_resnet_cache
from src.strategies.minimax import MinimaxAgent

# ---------------------------------------------------------------------------
# Official External Engine Catalogs
# ---------------------------------------------------------------------------

FAIRY_STOCKFISH_URL = (
    "https://github.com/fairy-stockfish/Fairy-Stockfish/releases/download/"
    "fairy_sf_14/fairy-stockfish-largeboard_x86-64-modern.exe"
)
FAIRY_STOCKFISH_FILENAME = "fairy-stockfish-largeboard_x86-64-modern.exe"

# Official published Gomocup Freestyle BayesElo ratings from https://gomocup.org/elo-ratings/
GOMOCUP_CANDIDATES: list[tuple[str, str, float, str]] = [
    ("PUREGM21", "PUREGM 2021", 1043.0, "https://download.gomocup.com/ai/PUREGM21.zip"),
    ("SPARKLE", "SPARKLE 2017", 1136.0, "https://download.gomocup.com/ai/SPARKLE.zip"),
    ("EULRING16", "EULRING 2016", 1253.0, "https://download.gomocup.com/ai/EULRING16.zip"),
    ("ZETOR17", "ZETOR 2017", 1376.0, "https://download.gomocup.com/ai/ZETOR17.zip"),
    ("PELA23", "PELA 2023", 1509.0, "https://download.gomocup.com/ai/PELA23.zip"),
    ("CARBON17", "CARBON 2017", 1672.0, "https://download.gomocup.com/ai/CARBON17.zip"),
    ("SLOWRENJU20", "SLOWRENJU 2020", 1845.0, "https://download.gomocup.com/ai/SLOWRENJU20.zip"),
    ("WINE18", "WINE 2018", 1891.0, "https://download.gomocup.com/ai/WINE18.zip"),
    ("YIXIN18", "YIXIN 2018", 2217.0, "https://download.gomocup.com/ai/YIXIN18.zip"),
]

# Same 6 verified classical 2-ply Xiangqi openings used in evaluate_milestones._balanced_openings
XIANGQI_OPENING_PAIRS: tuple[tuple[tuple[int, int, int, int], tuple[int, int, int, int]], ...] = (
    ((7, 1, 7, 4), (0, 1, 2, 2)),
    ((6, 4, 5, 4), (3, 4, 4, 4)),
    ((9, 2, 7, 4), (0, 7, 2, 6)),
    ((9, 1, 7, 2), (0, 1, 2, 2)),
    ((7, 7, 7, 4), (0, 7, 2, 6)),
    ((6, 2, 5, 2), (3, 6, 4, 6)),
)

XIANGQI_FEN_PIECES = {
    1: "K",
    2: "A",
    3: "B",
    4: "N",
    5: "R",
    6: "C",
    7: "P",
    -1: "k",
    -2: "a",
    -3: "b",
    -4: "n",
    -5: "r",
    -6: "c",
    -7: "p",
}

_UCI_MOVE_RE = re.compile(r"^([a-i])(10|[0-9])([a-i])(10|[0-9])$")
_GOMOCUP_COORD_RE = re.compile(r"^\s*(\d{1,2})\s*,\s*(\d{1,2})\s*$")
_UCI_ELO_OPT_RE = re.compile(
    r"option\s+name\s+UCI_Elo\s+type\s+spin\s+default\s+(-?\d+)\s+min\s+(-?\d+)\s+max\s+(-?\d+)",
    re.IGNORECASE,
)

CSV_FIELDS = [
    "game",
    "participant",
    "kind",
    "milestone",
    "internal_bt_elo",
    "external_elo",
    "external_elo_ci95",
    "external_points",
    "external_games",
    "external_score_pct",
    "avg_ms_per_move",
    "oracle_losses",
    "anchor_breakdown",
]


# ---------------------------------------------------------------------------
# 1.1 Mathematical External Elo MLE + Fisher 95% CI & Internal Elo Loader
# ---------------------------------------------------------------------------


def fit_anchored_mle_elo_with_ci(
    results: list[tuple[float, int, float]],
    prior_elo: float | None = None,
) -> tuple[float, float]:
    """Compute exact 1D Maximum-Likelihood Elo and 95% Fisher CI against fixed-Elo anchors.

    Args:
        results: list of `(points_scored, num_games, opponent_official_elo)`.
        prior_elo: weak boundary-regularizing virtual draw prior center (0.25 pts / 0.5 games)
            so 0% or 100% sweeps stay finite. Defaults to the game-weighted mean opponent Elo.

    Returns:
        `(elo, ci95)` rounded to 1 decimal place.
    """
    valid = [(float(w), int(n), float(r)) for w, n, r in results if int(n) > 0]
    if not valid:
        return (round(float(prior_elo), 1) if prior_elo is not None else 1500.0, 999.9)

    if prior_elo is None:
        total_n = sum(n for _, n, _ in valid)
        prior_center = sum(n * r for _, n, r in valid) / max(1, total_n)
    else:
        prior_center = float(prior_elo)

    obs: list[tuple[float, float, float]] = [(w, float(n), r) for w, n, r in valid]
    obs.append((0.25, 0.5, prior_center))

    target_wins = sum(w for w, _, _ in obs)
    lo, hi = -200.0, 3600.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        expected = 0.0
        for _, n_games, opp_elo in obs:
            expected += n_games / (1.0 + 10.0 ** ((opp_elo - mid) / 400.0))
        if expected < target_wins:
            lo = mid
        else:
            hi = mid

    elo = 0.5 * (lo + hi)
    scale = math.log(10.0) / 400.0
    fisher = 0.0
    for _, n_games, opp_elo in obs:
        p = 1.0 / (1.0 + 10.0 ** ((opp_elo - elo) / 400.0))
        fisher += (scale * scale) * n_games * p * (1.0 - p)

    ci95 = 1.96 / math.sqrt(max(fisher, 1e-12))
    return round(elo, 1), round(ci95, 1)


def _parse_internal_bt_elos(cross_md_path: Path) -> dict[tuple[str, str], float]:
    """Parse `(game_name, participant_label) -> internal_bt_elo` from cross_milestone_elo.md."""
    out: dict[tuple[str, str], float] = {}
    path = Path(cross_md_path)
    if not path.is_file():
        return out

    current_game: str | None = None
    header_re = re.compile(r"^##\s+([A-Z_]+)\s+—", re.IGNORECASE)
    row_re = re.compile(r"^\|\s*#\d+\s*\|\s*(.+?)\s*\|\s*\*\*(-?\d+(?:\.\d+)?)\*\*\s*\|")
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        m_hdr = header_re.match(line)
        if m_hdr:
            current_game = m_hdr.group(1).strip().lower()
            continue
        if current_game is None:
            continue
        m_row = row_re.match(line)
        if m_row:
            label = m_row.group(1).strip()
            elo = float(m_row.group(2))
            out[(current_game, label)] = elo
    return out


# ---------------------------------------------------------------------------
# 1.2 Non-Blocking Windows-Safe Subprocess I/O Helper
# ---------------------------------------------------------------------------


class _LineProcess:
    """Line-oriented subprocess wrapper with daemon reader thread and hard timeouts."""

    def __init__(self, exe_path: Path, args: list[str] | None = None, cwd: Path | None = None):
        self.exe_path = Path(exe_path).resolve()
        cmd = [str(self.exe_path)] + (list(args) if args else [])
        work_dir = Path(cwd).resolve() if cwd is not None else self.exe_path.parent
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(work_dir),
            creationflags=creationflags,
        )
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._closed = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        try:
            assert self.proc.stdout is not None
            for raw in self.proc.stdout:
                self._queue.put(raw.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            self._queue.put(None)

    def is_alive(self) -> bool:
        return (not self._closed) and (self.proc.poll() is None)

    def send(self, line: str) -> None:
        if self._closed or self.proc.stdin is None or self.proc.poll() is not None:
            raise RuntimeError(f"Subprocess {self.exe_path.name} is not running")
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise RuntimeError(f"Failed writing to {self.exe_path.name}: {exc}") from exc

    def read_until(self, predicate, timeout_sec: float = 5.0) -> list[str]:
        deadline = time.perf_counter() + max(0.05, float(timeout_sec))
        lines: list[str] = []
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                self.close()
                raise TimeoutError(
                    f"Timed out after {timeout_sec:.2f}s waiting on {self.exe_path.name} "
                    f"(last lines: {lines[-4:]})"
                )
            try:
                item = self._queue.get(timeout=min(rem, 0.25))
            except queue.Empty:
                if self.proc.poll() is not None and self._queue.empty():
                    self.close()
                    raise RuntimeError(
                        f"Process {self.exe_path.name} exited early (rc={self.proc.returncode}); "
                        f"last lines: {lines[-4:]}"
                    )
                continue
            if item is None:
                self.close()
                raise RuntimeError(
                    f"EOF from {self.exe_path.name} (rc={self.proc.returncode}); last lines: {lines[-4:]}"
                )
            lines.append(item)
            if predicate(item):
                return lines

    def close(self, quit_cmd: str | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if quit_cmd and self.proc.poll() is None and self.proc.stdin is not None:
                try:
                    self.proc.stdin.write(quit_cmd + "\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=0.35)
                except subprocess.TimeoutExpired:
                    pass
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    try:
                        self.proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        finally:
            for stream in (self.proc.stdin, self.proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


# ---------------------------------------------------------------------------
# Download Helper
# ---------------------------------------------------------------------------


def _download_file(url: str, dest: Path, min_bytes: int = 1024, timeout_sec: float = 60.0) -> Path:
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "UET-CS2046-ExternalEloEvaluator/1.0"},
    )
    try:
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp, part.open("wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
        except Exception as py_exc:
            # Fallback to OS-native curl (uses Windows Schannel trust store with full TLS verification)
            curl_bin = "curl.exe" if os.name == "nt" else "curl"
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            res = subprocess.run(
                [
                    curl_bin,
                    "-fsSL",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "25",
                    "--max-time",
                    str(int(max(30, timeout_sec))),
                    "-o",
                    str(part),
                    url,
                ],
                capture_output=True,
                text=True,
                creationflags=creationflags,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"urllib failed ({py_exc}); curl failed (rc={res.returncode}): {res.stderr.strip()}"
                ) from py_exc
        if not part.is_file() or part.stat().st_size < min_bytes:
            sz = part.stat().st_size if part.is_file() else 0
            raise RuntimeError(f"Downloaded file too small ({sz} bytes) from {url}")
        os.replace(part, dest)
        return dest
    finally:
        if part.exists():
            try:
                part.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 1.3 Xiangqi UCI Protocol Utilities & Fairy-Stockfish 14 Wrapper
# ---------------------------------------------------------------------------


def xiangqi_state_to_fen(state: State) -> str:
    """Convert an internal 9x10 Xiangqi `State` into a standard Fairy-Stockfish Xiangqi FEN."""
    ranks: list[str] = []
    board = state.board
    for r in range(10):
        base = r * 9
        empty = 0
        row_parts: list[str] = []
        for c in range(9):
            piece = board[base + c]
            if piece == 0:
                empty += 1
            else:
                if empty > 0:
                    row_parts.append(str(empty))
                    empty = 0
                row_parts.append(XIANGQI_FEN_PIECES[piece])
        if empty > 0:
            row_parts.append(str(empty))
        ranks.append("".join(row_parts))
    side = "w" if state.to_move == 1 else "b"
    halfmove = max(0, int(state.halfmove_clock))
    fullmove = max(1, (len(state.history) // 2) + 1) if state.history else 1
    return f"{'/'.join(ranks)} {side} - - {halfmove} {fullmove}"


def xiangqi_step_to_uci(move: tuple[int, int, int, int], rank_base: int = 1) -> str:
    """Convert `(from_r, from_c, to_r, to_c)` into Xiangqi UCI coordinate move string.

    Supports both standard UCI `1..10` ranks (`rank_base=1`, row 9 -> rank 1, row 0 -> rank 10)
    and Cyclone `0..9` ranks (`rank_base=0`, row 9 -> rank 0, row 0 -> rank 9).
    """
    if rank_base not in (0, 1):
        raise ValueError(f"rank_base must be 0 or 1, got {rank_base}")
    fr, fc, tr, tc = move
    top = 10 if rank_base == 1 else 9
    return f"{chr(ord('a') + fc)}{top - fr}{chr(ord('a') + tc)}{top - tr}"


def xiangqi_uci_to_step(token: str, rank_base: int = 1) -> tuple[int, int, int, int]:
    """Parse Xiangqi UCI coordinate move string (including 2-digit rank 10) into `(fr, fc, tr, tc)`."""
    if rank_base not in (0, 1):
        raise ValueError(f"rank_base must be 0 or 1, got {rank_base}")
    clean = token.strip().lower()
    m = _UCI_MOVE_RE.match(clean)
    if not m:
        raise ValueError(f"Invalid Xiangqi UCI move token: {token!r}")
    f1, r1_s, f2, r2_s = m.groups()
    r1, r2 = int(r1_s), int(r2_s)
    if rank_base == 1:
        if not (1 <= r1 <= 10 and 1 <= r2 <= 10):
            raise ValueError(f"Rank out of 1..10 bounds in UCI move {token!r}")
        top = 10
    else:
        if not (0 <= r1 <= 9 and 0 <= r2 <= 9):
            raise ValueError(f"Rank out of 0..9 bounds in UCI move {token!r}")
        top = 9
    return (top - r1, ord(f1) - ord("a"), top - r2, ord(f2) - ord("a"))


def ensure_fairy_stockfish(external_dir: Path) -> Path:
    dest = Path(external_dir) / "fairy_stockfish" / FAIRY_STOCKFISH_FILENAME
    return _download_file(FAIRY_STOCKFISH_URL, dest, min_bytes=500_000, timeout_sec=120.0)


def build_xiangqi_uci_elo_ladder(min_elo: int, max_elo: int) -> list[int]:
    """Select well-spaced official UCI_Elo levels strictly inside Fairy-Stockfish's `[min_elo, max_elo]`."""
    if min_elo <= 550:
        # 9-level dense ladder: resolves MCTS/Gumbel (500..1050), Python AB (1050..1350),
        # and C++17 PVS+Heuristic vs PVS+NNUE at 125-Elo spacing (1550..2050).
        raw = [max(min_elo, 500), 750, 1050, 1350, 1550, 1675, 1800, 1925, 2050]
    elif min_elo <= 1150:
        raw = [max(min_elo, 1100), 1350, 1550, 1675, 1800, 1925, 2050]
    else:
        raw = [min_elo, 1500, 1650, 1775, 1900, 2050]
    clamped: list[int] = []
    for elo in raw:
        val = max(min_elo, min(max_elo, int(elo)))
        if val not in clamped:
            clamped.append(val)
    return clamped


def probe_fairy_stockfish(exe_path: Path) -> dict:
    """Probe Fairy-Stockfish 14 UCI options, UCI_Elo bounds, and Xiangqi coordinate rank_base."""
    proc = _LineProcess(exe_path)
    try:
        proc.send("uci")
        uci_lines = proc.read_until(lambda s: s.strip() == "uciok", timeout_sec=10.0)

        min_elo, max_elo = 1350, 2850
        has_limit_strength = False
        has_variant = False
        engine_id = "Fairy-Stockfish"
        for line in uci_lines:
            if line.startswith("id name "):
                engine_id = line[len("id name ") :].strip()
            if "option name UCI_LimitStrength" in line:
                has_limit_strength = True
            if "option name UCI_Variant" in line:
                has_variant = True
            m = _UCI_ELO_OPT_RE.search(line)
            if m:
                min_elo = int(m.group(2))
                max_elo = int(m.group(3))

        if not has_variant:
            raise RuntimeError("Engine does not advertise UCI_Variant option")
        if not has_limit_strength:
            raise RuntimeError("Engine does not advertise UCI_LimitStrength option")

        proc.send("setoption name UCI_Variant value xiangqi")
        proc.send("setoption name Threads value 1")
        proc.send("setoption name Hash value 32")
        proc.send("setoption name UCI_LimitStrength value true")
        proc.send(f"setoption name UCI_Elo value {min_elo}")
        proc.send("isready")
        proc.read_until(lambda s: s.strip() == "readyok", timeout_sec=10.0)

        proc.send("position startpos")
        proc.send("go depth 1")
        go_lines = proc.read_until(lambda s: s.strip().startswith("bestmove "), timeout_sec=10.0)
        best_tok = go_lines[-1].strip().split()[1]

        xq = Xiangqi()
        init_legal = set(xq.legal_moves(xq.initial_state()))
        detected_rank_base = None
        for rb in (1, 0):
            try:
                mv = xiangqi_uci_to_step(best_tok, rank_base=rb)
                if mv in init_legal:
                    detected_rank_base = rb
                    break
            except ValueError:
                continue
        if detected_rank_base is None:
            raise RuntimeError(
                f"Could not map Fairy-Stockfish startpos bestmove {best_tok!r} to any legal Xiangqi move"
            )

        # Also verify movetime search with UCI_LimitStrength active
        proc.send("position startpos")
        proc.send("go movetime 50")
        mt_lines = proc.read_until(lambda s: s.strip().startswith("bestmove "), timeout_sec=10.0)
        mt_tok = mt_lines[-1].strip().split()[1]
        mt_mv = xiangqi_uci_to_step(mt_tok, rank_base=detected_rank_base)
        if mt_mv not in init_legal:
            raise RuntimeError(f"movetime bestmove {mt_tok!r} mapped to illegal move {mt_mv}")

        return {
            "engine_id": engine_id,
            "exe_path": str(Path(exe_path).resolve()),
            "min_elo": min_elo,
            "max_elo": max_elo,
            "rank_base": detected_rank_base,
            "probe_move": best_tok,
            "uci_elo_ladder": build_xiangqi_uci_elo_ladder(min_elo, max_elo),
        }
    finally:
        proc.close(quit_cmd="quit")


class FairyStockfishXiangqiAgent:
    """UCI subprocess adapter for Fairy-Stockfish 14 (`UCI_Variant=xiangqi`, `UCI_LimitStrength=true`)."""

    def __init__(
        self,
        game: Xiangqi,
        exe_path: Path,
        target_elo: int,
        rank_base: int = 1,
        movetime_ms: int = 100,
    ):
        self.game = game
        self.exe_path = Path(exe_path)
        self.target_elo = int(target_elo)
        self.rank_base = int(rank_base)
        self.movetime_ms = int(movetime_ms)
        self._proc: _LineProcess | None = None
        self._base_pos: str = "startpos"
        self._uci_moves: list[str] = []
        self._last_post_state: State | None = None
        self.fallback_count = 0

        # Precompute lookup maps for the 6 balanced 2-ply Xiangqi openings
        st0 = game.initial_state()
        self._op2_by_board: dict[tuple[tuple[int, ...], int], tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = {}
        self._op2_by_zobrist: dict[int, tuple[State, tuple[tuple[int, int, int, int], tuple[int, int, int, int]]]] = {}
        for m1, m2 in XIANGQI_OPENING_PAIRS:
            s2 = game.apply_move(game.apply_move(st0, m1), m2)
            self._op2_by_board[(s2.board, s2.to_move)] = (m1, m2)
            self._op2_by_zobrist[s2.zobrist] = (s2, (m1, m2))

    def _ensure_started(self) -> _LineProcess:
        if self._proc is not None and self._proc.is_alive():
            return self._proc
        self.close()
        proc = _LineProcess(self.exe_path)
        proc.send("uci")
        proc.read_until(lambda s: s.strip() == "uciok", timeout_sec=10.0)
        proc.send("setoption name UCI_Variant value xiangqi")
        proc.send("setoption name Threads value 1")
        proc.send("setoption name Hash value 32")
        proc.send("setoption name UCI_LimitStrength value true")
        proc.send(f"setoption name UCI_Elo value {self.target_elo}")
        proc.send("isready")
        proc.read_until(lambda s: s.strip() == "readyok", timeout_sec=10.0)
        self._proc = proc
        return proc

    def close(self) -> None:
        if self._proc is not None:
            self._proc.close(quit_cmd="quit")
            self._proc = None
        self._last_post_state = None
        self._uci_moves = []

    def _sync_position(self, proc: _LineProcess, state: State) -> None:
        # Check if `state` is the exact 1-ply opponent reply continuing the current tracked game
        if self._last_post_state is not None and state.last_move is not None:
            try:
                expected = self.game.apply_move(self._last_post_state, state.last_move)
                if expected.board == state.board and expected.to_move == state.to_move:
                    self._uci_moves.append(xiangqi_step_to_uci(state.last_move, self.rank_base))
                    return
            except Exception:
                pass

        # Otherwise start a fresh tracked game inside Fairy-Stockfish
        proc.send("ucinewgame")
        proc.send("isready")
        proc.read_until(lambda s: s.strip() == "readyok", timeout_sec=10.0)

        key = (state.board, state.to_move)
        if key in self._op2_by_board:
            m1, m2 = self._op2_by_board[key]
            self._base_pos = "startpos"
            self._uci_moves = [
                xiangqi_step_to_uci(m1, self.rank_base),
                xiangqi_step_to_uci(m2, self.rank_base),
            ]
            return

        if len(state.history) == 4 and state.last_move is not None and state.history[2] in self._op2_by_zobrist:
            s2, (m1, m2) = self._op2_by_zobrist[state.history[2]]
            try:
                s3 = self.game.apply_move(s2, state.last_move)
                if s3.board == state.board and s3.to_move == state.to_move:
                    self._base_pos = "startpos"
                    self._uci_moves = [
                        xiangqi_step_to_uci(m1, self.rank_base),
                        xiangqi_step_to_uci(m2, self.rank_base),
                        xiangqi_step_to_uci(state.last_move, self.rank_base),
                    ]
                    return
            except Exception:
                pass

        self._base_pos = f"fen {xiangqi_state_to_fen(state)}"
        self._uci_moves = []

    def _query_move(self, state: State, movetime_ms: int, force_fen: bool = False) -> tuple[str, tuple[int, int, int, int]]:
        proc = self._ensure_started()
        if force_fen:
            proc.send("ucinewgame")
            proc.send("isready")
            proc.read_until(lambda s: s.strip() == "readyok", timeout_sec=10.0)
            self._base_pos = f"fen {xiangqi_state_to_fen(state)}"
            self._uci_moves = []
        else:
            self._sync_position(proc, state)

        if self._uci_moves:
            pos_cmd = f"position {self._base_pos} moves {' '.join(self._uci_moves)}"
        else:
            pos_cmd = f"position {self._base_pos}"
        proc.send(pos_cmd)
        proc.send(f"go movetime {movetime_ms}")
        timeout_sec = max(6.0, movetime_ms / 1000.0 + 6.0)
        lines = proc.read_until(lambda s: s.strip().startswith("bestmove "), timeout_sec=timeout_sec)
        parts = lines[-1].strip().split()
        if len(parts) < 2 or parts[1] in ("(none)", "0000"):
            raise RuntimeError(f"Fairy-Stockfish returned non-move: {lines[-1]!r}")
        tok = parts[1]
        return tok, xiangqi_uci_to_step(tok, self.rank_base)

    def select_move(self, state: State, legal_moves, budget: dict, rng: random.Random) -> Decision:
        movetime_ms = int(budget.get("movetime_ms", self.movetime_ms))
        legal_set = set(legal_moves)
        for attempt in range(2):
            try:
                tok, mv = self._query_move(state, movetime_ms, force_fen=(attempt == 1))
                if mv in legal_set:
                    self._uci_moves.append(xiangqi_step_to_uci(mv, self.rank_base))
                    self._last_post_state = self.game.apply_trusted_move(state, mv)
                    return Decision(move=mv, metrics={"uci_move": tok, "uci_elo": self.target_elo})
                raise RuntimeError(f"Illegal Fairy-Stockfish move {tok} -> {mv}")
            except Exception:
                self.close()
                if attempt == 1:
                    break

        self.fallback_count += 1
        mv = rng.choice(list(legal_moves))
        self._last_post_state = None
        return Decision(move=mv, metrics={"uci_move": "fallback", "uci_elo": self.target_elo, "fallback": True})


# ---------------------------------------------------------------------------
# 1.4 Gomocup Official Engines Protocol Utilities, Downloader & Wrapper
# ---------------------------------------------------------------------------


def gomocup_format_board_commands(state: State, size: int = 15) -> list[str]:
    """Format a ConnectN `State` into Gomocup `BOARD ... DONE` lines in strict alternating order.

    Gomocup `BOARD` field codes:
      `1` = stone belonging to the AI brain receiving `BOARD` (`state.to_move`)
      `2` = opponent's stone (`-state.to_move`)

    Important: High-rated Gomocup engines such as `YIXIN 2018` ignore the `field` column and assign
    alternating stone colors by line index, expecting the final line before `DONE` to be the
    opponent's last move (`2`). Interleaving stones strictly (`2,1,2,...,2` when `len(opp)==len(own)+1`,
    or `1,2,1,...,2` when `len(own)==len(opp)`) guarantees 100% compatibility across all brains.
    """
    my_stone = state.to_move
    own_cells: list[tuple[int, int]] = []
    opp_cells: list[tuple[int, int]] = []
    for idx, val in enumerate(state.board):
        if val == 0:
            continue
        r, c = divmod(idx, size)
        if val == my_stone:
            own_cells.append((c, r))
        else:
            opp_cells.append((c, r))

    cmds = ["BOARD"]
    if len(opp_cells) == len(own_cells) + 1:
        # Engine is Second Player (to_move == -1): 2, 1, 2, 1, ..., 2
        for i in range(len(own_cells)):
            oc, orow = opp_cells[i]
            mc, mrow = own_cells[i]
            cmds.append(f"{oc},{orow},2")
            cmds.append(f"{mc},{mrow},1")
        oc, orow = opp_cells[-1]
        cmds.append(f"{oc},{orow},2")
    elif len(own_cells) == len(opp_cells):
        # Engine is First Player (to_move == 1): 1, 2, 1, 2, ..., 1, 2
        for i in range(len(own_cells)):
            mc, mrow = own_cells[i]
            oc, orow = opp_cells[i]
            cmds.append(f"{mc},{mrow},1")
            cmds.append(f"{oc},{orow},2")
    else:
        # Synthetic imbalanced board fallback: interleave starting with longer list (`2` on tie)
        first_opp = len(opp_cells) >= len(own_cells)
        i = j = 0
        turn_opp = first_opp
        while i < len(opp_cells) or j < len(own_cells):
            if turn_opp and i < len(opp_cells):
                oc, orow = opp_cells[i]
                cmds.append(f"{oc},{orow},2")
                i += 1
            elif (not turn_opp) and j < len(own_cells):
                mc, mrow = own_cells[j]
                cmds.append(f"{mc},{mrow},1")
                j += 1
            elif i < len(opp_cells):
                oc, orow = opp_cells[i]
                cmds.append(f"{oc},{orow},2")
                i += 1
            else:
                mc, mrow = own_cells[j]
                cmds.append(f"{mc},{mrow},1")
                j += 1
            turn_opp = not turn_opp

    cmds.append("DONE")
    return cmds


def gomocup_parse_move_line(line: str, size: int = 15) -> tuple[int, int] | None:
    """Parse one stdout line from a Gomocup brain into `(row, col)` or `None` for noise lines."""
    stripped = line.strip()
    if not stripped:
        return None
    upper = stripped.upper()
    if upper.startswith(("MESSAGE", "DEBUG", "SUGGEST", "UNKNOWN")):
        return None
    m = _GOMOCUP_COORD_RE.match(stripped)
    if not m:
        return None
    col, row = int(m.group(1)), int(m.group(2))
    if 0 <= row < size and 0 <= col < size:
        return (row, col)
    return None


def _discover_pbrain_exe(extract_dir: Path) -> Path | None:
    candidates: list[Path] = []
    for p in Path(extract_dir).rglob("*.exe"):
        if "__MACOSX" in p.parts:
            continue
        if p.name.lower().startswith("pbrain"):
            candidates.append(p)
    if not candidates:
        for p in Path(extract_dir).rglob("*.exe"):
            if "__MACOSX" not in p.parts:
                candidates.append(p)
    if not candidates:
        return None

    def _rank(path: Path) -> tuple[int, int, int, str]:
        stem = path.stem.lower()
        is_pbrain = 0 if stem.startswith("pbrain") else 1
        is_64 = 0 if "64" in stem else 1
        return (is_pbrain, is_64, len(stem), str(path))

    candidates.sort(key=_rank)
    return candidates[0]


def _send_gomocup_info(proc: _LineProcess, movetime_ms: int) -> None:
    proc.send(f"INFO timeout_turn {int(movetime_ms)}")
    proc.send("INFO timeout_match 600000")
    proc.send("INFO time_left 600000")
    proc.send("INFO max_memory 134217728")
    proc.send("INFO game_type 0")
    proc.send("INFO rule 0")


def _read_gomocup_move(proc: _LineProcess, size: int = 15, timeout_sec: float = 5.0) -> tuple[int, int]:
    found: list[tuple[int, int]] = []

    def _pred(line: str) -> bool:
        stripped = line.strip()
        if stripped.upper().startswith("ERROR"):
            raise RuntimeError(f"Gomocup engine error: {stripped}")
        mv = gomocup_parse_move_line(stripped, size=size)
        if mv is not None:
            found.append(mv)
            return True
        return False

    proc.read_until(_pred, timeout_sec=timeout_sec)
    return found[0]


def verify_gomocup_engine(exe_path: Path, movetime_ms: int = 100) -> tuple[bool, bool, str]:
    """Run a live Windows x64 protocol self-test on a downloaded Gomocup `pbrain-*.exe`.

    Returns:
        `(ok, supports_restart, detail_message)`
    """
    proc = _LineProcess(exe_path)
    try:
        proc.send("START 15")
        proc.read_until(lambda s: s.strip().upper().startswith("OK"), timeout_sec=5.0)
        _send_gomocup_info(proc, movetime_ms)

        # Test 1: 2-stone BOARD ... DONE
        proc.send("BOARD")
        proc.send("7,7,1")
        proc.send("7,8,2")
        proc.send("DONE")
        mv1 = _read_gomocup_move(proc, size=15, timeout_sec=max(5.0, movetime_ms / 1000.0 + 4.0))
        if mv1 in {(7, 7), (8, 7)}:
            return False, False, f"returned occupied cell on BOARD: {mv1}"

        # Test 2: incremental TURN on an unoccupied cell
        opp_mv = (6, 6) if mv1 != (6, 6) else (6, 8)
        proc.send(f"TURN {opp_mv[1]},{opp_mv[0]}")
        mv2 = _read_gomocup_move(proc, size=15, timeout_sec=max(5.0, movetime_ms / 1000.0 + 4.0))
        if mv2 in {(7, 7), (8, 7), mv1, opp_mv}:
            return False, False, f"returned occupied cell on TURN: {mv2}"

        # Test 3: detect whether RESTART is supported cleanly + tactical open-3 block check
        supports_restart = False
        blocks_open3 = False
        try:
            proc.send("RESTART")
            r_lines = proc.read_until(
                lambda s: s.strip().upper().startswith(("OK", "UNKNOWN", "ERROR")),
                timeout_sec=3.0,
            )
            if r_lines[-1].strip().upper().startswith("OK"):
                _send_gomocup_info(proc, movetime_ms)
                # Strictly alternating 5-stone position: opponent has open-3 on row 6: (6,6), (6,7), (6,8)
                proc.send("BOARD")
                proc.send("6,6,2")
                proc.send("7,7,1")
                proc.send("7,6,2")
                proc.send("8,7,1")
                proc.send("8,6,2")
                proc.send("DONE")
                mv3 = _read_gomocup_move(proc, size=15, timeout_sec=max(5.0, movetime_ms / 1000.0 + 4.0))
                if mv3 not in {(6, 6), (7, 7), (6, 7), (7, 8), (6, 8)}:
                    supports_restart = True
                    blocks_open3 = mv3 in {(6, 5), (6, 9)}
        except Exception:
            supports_restart = False

        return True, supports_restart, f"OK (mv1={mv1}, mv2={mv2}, restart={supports_restart}, block3={blocks_open3})"
    except Exception as exc:
        return False, False, str(exc)
    finally:
        proc.close(quit_cmd="END")


def ensure_and_verify_gomocup_engines(external_dir: Path, movetime_ms: int = 200) -> list[dict]:
    """Download, extract, self-test, and select up to 6 verified official Gomocup anchors."""
    base = Path(external_dir) / "gomocup"
    archives_dir = base / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    verified: dict[str, dict] = {}
    for eng_id, display_name, official_elo, url in GOMOCUP_CANDIDATES:
        zip_path = archives_dir / f"{eng_id}.zip"
        ext_dir = base / eng_id
        try:
            _download_file(url, zip_path, min_bytes=2048, timeout_sec=90.0)
            exe = _discover_pbrain_exe(ext_dir) if ext_dir.is_dir() else None
            if exe is None:
                ext_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(ext_dir)
                exe = _discover_pbrain_exe(ext_dir)
            if exe is None:
                print(f"[Gomocup] SKIP {eng_id} ({display_name}): no .exe found in archive", flush=True)
                continue
            ok, supports_restart, detail = verify_gomocup_engine(exe, movetime_ms=movetime_ms)
            if ok:
                verified[eng_id] = {
                    "id": eng_id,
                    "name": display_name,
                    "official_elo": float(official_elo),
                    "exe_path": str(exe.resolve()),
                    "supports_restart": bool(supports_restart),
                    "detail": detail,
                }
                print(
                    f"[Gomocup] PASS {eng_id:<12s} | {display_name:<15s} | Elo={official_elo:6.1f} | "
                    f"{exe.name} | {detail}",
                    flush=True,
                )
            else:
                print(
                    f"[Gomocup] FAIL {eng_id:<12s} | {display_name:<15s} | {exe.name} | {detail}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[Gomocup] ERR  {eng_id:<12s} | {display_name:<15s} | {exc}", flush=True)

    # Select 6 well-spaced official anchors spanning ~1043..2217
    slot_preferences = [
        ["SPARKLE", "PUREGM21", "EULRING16"],
        ["ZETOR17", "EULRING16"],
        ["PELA23"],
        ["CARBON17"],
        ["WINE18", "SLOWRENJU20"],
        ["YIXIN18"],
    ]
    chosen_ids: set[str] = set()
    selected: list[dict] = []
    for slot in slot_preferences:
        for eid in slot:
            if eid in verified and eid not in chosen_ids:
                selected.append(verified[eid])
                chosen_ids.add(eid)
                break
    # Backfill up to 6 if any slot was unavailable
    for eng_id, _, _, _ in GOMOCUP_CANDIDATES:
        if len(selected) >= 6:
            break
        if eng_id in verified and eng_id not in chosen_ids:
            selected.append(verified[eng_id])
            chosen_ids.add(eng_id)

    selected.sort(key=lambda d: d["official_elo"])
    return selected


class GomocupEngineAgent:
    """Gomocup Pipe Protocol subprocess adapter for official 15x15 Freestyle Gomoku brains."""

    def __init__(
        self,
        game,
        exe_path: Path,
        official_elo: float,
        engine_name: str,
        supports_restart: bool = False,
        movetime_ms: int = 100,
    ):
        self.game = game
        self.size = int(getattr(game, "size", 15))
        self.exe_path = Path(exe_path)
        self.official_elo = float(official_elo)
        self.engine_name = str(engine_name)
        self.supports_restart = bool(supports_restart)
        self.movetime_ms = int(movetime_ms)
        self._proc: _LineProcess | None = None
        self._synced_board: tuple[int, ...] | None = None
        self.fallback_count = 0

    def _spawn(self, movetime_ms: int) -> _LineProcess:
        self.close()
        proc = _LineProcess(self.exe_path)
        proc.send(f"START {self.size}")
        proc.read_until(lambda s: s.strip().upper().startswith("OK"), timeout_sec=5.0)
        _send_gomocup_info(proc, movetime_ms)
        self._proc = proc
        self._synced_board = None
        return proc

    def close(self) -> None:
        if self._proc is not None:
            self._proc.close(quit_cmd="END")
            self._proc = None
        self._synced_board = None

    def _query_move(self, state: State, movetime_ms: int, force_board: bool = False) -> tuple[int, int]:
        timeout_sec = max(5.0, movetime_ms / 1000.0 + 5.0)
        use_turn_coord: tuple[int, int] | None = None

        if (not force_board) and self._proc is not None and self._proc.is_alive() and self._synced_board is not None:
            diffs = [i for i, (a, b) in enumerate(zip(self._synced_board, state.board)) if a != b]
            if len(diffs) == 1 and self._synced_board[diffs[0]] == 0 and state.board[diffs[0]] == -state.to_move:
                r_opp, c_opp = divmod(diffs[0], self.size)
                use_turn_coord = (r_opp, c_opp)

        if use_turn_coord is not None:
            assert self._proc is not None
            r_opp, c_opp = use_turn_coord
            self._proc.send("INFO time_left 600000")
            self._proc.send(f"TURN {c_opp},{r_opp}")
            return _read_gomocup_move(self._proc, size=self.size, timeout_sec=timeout_sec)

        # Fresh game or full board reload
        if (not force_board) and self._proc is not None and self._proc.is_alive() and self.supports_restart:
            if self._synced_board is not None:
                self._proc.send("RESTART")
                self._proc.read_until(lambda s: s.strip().upper().startswith("OK"), timeout_sec=4.0)
                _send_gomocup_info(self._proc, movetime_ms)
            proc = self._proc
        else:
            proc = self._spawn(movetime_ms)

        proc.send("INFO time_left 600000")
        for cmd in gomocup_format_board_commands(state, size=self.size):
            proc.send(cmd)
        return _read_gomocup_move(proc, size=self.size, timeout_sec=timeout_sec)

    def select_move(self, state: State, legal_moves, budget: dict, rng: random.Random) -> Decision:
        movetime_ms = int(budget.get("movetime_ms", self.movetime_ms))
        legal_set = set(legal_moves)
        for attempt in range(2):
            try:
                mv = self._query_move(state, movetime_ms, force_board=(attempt == 1))
                if mv in legal_set:
                    next_board = list(state.board)
                    next_board[mv[0] * self.size + mv[1]] = state.to_move
                    self._synced_board = tuple(next_board)
                    return Decision(move=mv, metrics={"official_elo": self.official_elo, "engine": self.engine_name})
                raise RuntimeError(f"Illegal Gomocup move {mv} from {self.engine_name}")
            except Exception:
                self.close()
                if attempt == 1:
                    break

        self.fallback_count += 1
        mv = rng.choice(list(legal_moves))
        self._synced_board = None
        return Decision(move=mv, metrics={"official_elo": self.official_elo, "engine": self.engine_name, "fallback": True})


# ---------------------------------------------------------------------------
# 1.5 Multiprocessing Worker Cache & Pairing Runner
# ---------------------------------------------------------------------------

_EXT_WORKER_CACHE: dict = {}
_EXT_CLEANUP_REGISTERED = False


def _cleanup_ext_worker_cache() -> None:
    for key, val in list(_EXT_WORKER_CACHE.items()):
        if isinstance(key, tuple) and key and key[0] == "ext_bot":
            bot = val[0] if isinstance(val, tuple) else val
            close_fn = getattr(bot, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
    _EXT_WORKER_CACHE.clear()


def _worker_get_game(game_name: str):
    key = ("game", game_name)
    if key not in _EXT_WORKER_CACHE:
        _EXT_WORKER_CACHE[key] = make_game(game_name)
    return _EXT_WORKER_CACHE[key]


def _worker_get_internal_bot(game_name: str, spec: dict) -> tuple[object, dict]:
    kind = str(spec["kind"])
    m_dir_str = spec.get("milestone_dir")
    pvs_depth = spec.get("pvs_depth")
    pvs_cand = spec.get("pvs_candidates")
    pure_neural = bool(spec.get("pure_neural", False))
    key = ("int_bot", game_name, kind, m_dir_str, pvs_depth, pvs_cand, pure_neural)
    if key in _EXT_WORKER_CACHE:
        return _EXT_WORKER_CACHE[key]

    game = _worker_get_game(game_name)
    if kind in ("rand", "pb", "ab"):
        anchors = _build_anchors(game, fast_live=False)
        for a_kind, (a_bot, a_lim, _) in anchors.items():
            _EXT_WORKER_CACHE[("int_bot", game_name, a_kind, None, None, None, False)] = (a_bot, a_lim)
            _EXT_WORKER_CACHE[("int_bot", game_name, a_kind, None, None, None, True)] = (a_bot, a_lim)
        return _EXT_WORKER_CACHE[key]

    if kind == "pvs_heur":
        default_cand = 16 if game_name == "xiangqi" else (9 if game_name == "tic_tac_toe" else 12)
        default_depth = 9 if game_name == "tic_tac_toe" else (4 if game_name == "xiangqi" else 6)
        cand = int(pvs_cand) if pvs_cand is not None else default_cand
        depth = int(pvs_depth) if pvs_depth is not None else default_depth
        bot = MinimaxAgent(
            game,
            max_candidates=cand,
            alpha_beta=True,
            pvs=True,
            quiescence=True,
            eval_mode="heuristic",
            use_cpp=True,
        )
        lim = {"depth": depth, "timeout_seconds": 15.0}
        _EXT_WORKER_CACHE[key] = (bot, lim)
        return bot, lim

    if not m_dir_str:
        raise ValueError(f"Missing milestone_dir for spec={spec}")

    if kind == "pvs" and (pvs_depth is not None or pvs_cand is not None):
        _, n_pt = milestone_weight_paths(Path(m_dir_str), game_name)
        default_cand = 16 if game_name == "xiangqi" else (9 if game_name == "tic_tac_toe" else 12)
        default_depth = 9 if game_name == "tic_tac_toe" else (4 if game_name == "xiangqi" else 6)
        cand = int(pvs_cand) if pvs_cand is not None else default_cand
        depth = int(pvs_depth) if pvs_depth is not None else default_depth
        if pure_neural:
            from src.neural.cpp_bridge import make_pure_nnue_pvs_agent
            bot = make_pure_nnue_pvs_agent(
                game,
                max_candidates=cand,
                quiescence=True,
                nnue_weights=str(n_pt),
            )
        else:
            bot = MinimaxAgent(
                game,
                max_candidates=cand,
                alpha_beta=True,
                pvs=True,
                quiescence=True,
                eval_mode="nnue",
                nnue_weights=str(n_pt),
                use_cpp=True,
            )
        lim = {"depth": depth, "timeout_seconds": 15.0}
        _EXT_WORKER_CACHE[key] = (bot, lim)
        return bot, lim

    az_bot, az_lim, pvs_bot, pvs_lim = _build_sota_bots(
        game, Path(m_dir_str), fast_live=False, pure_neural=pure_neural
    )
    if az_bot is not None:
        _EXT_WORKER_CACHE[("int_bot", game_name, "az", m_dir_str, None, None, pure_neural)] = (az_bot, az_lim)
    if pvs_bot is not None:
        _EXT_WORKER_CACHE[("int_bot", game_name, "pvs", m_dir_str, None, None, pure_neural)] = (pvs_bot, pvs_lim)
    return _EXT_WORKER_CACHE[key]


def _worker_get_external_bot(game_name: str, ext_spec: dict) -> tuple[object, dict]:
    global _EXT_CLEANUP_REGISTERED
    if not _EXT_CLEANUP_REGISTERED:
        atexit.register(_cleanup_ext_worker_cache)
        _EXT_CLEANUP_REGISTERED = True

    key = ("ext_bot", game_name, ext_spec["id"], ext_spec["official_elo"], ext_spec["movetime_ms"])
    if key in _EXT_WORKER_CACHE:
        return _EXT_WORKER_CACHE[key]

    game = _worker_get_game(game_name)
    movetime_ms = int(ext_spec["movetime_ms"])
    if game_name == "xiangqi":
        bot = FairyStockfishXiangqiAgent(
            game=game,
            exe_path=Path(ext_spec["exe_path"]),
            target_elo=int(round(ext_spec["official_elo"])),
            rank_base=int(ext_spec["rank_base"]),
            movetime_ms=movetime_ms,
        )
        lim = {"movetime_ms": movetime_ms, "timeout_seconds": 15.0}
    elif game_name == "gomoku":
        bot = GomocupEngineAgent(
            game=game,
            exe_path=Path(ext_spec["exe_path"]),
            official_elo=float(ext_spec["official_elo"]),
            engine_name=str(ext_spec["name"]),
            supports_restart=bool(ext_spec.get("supports_restart", False)),
            movetime_ms=movetime_ms,
        )
        lim = {"movetime_ms": movetime_ms, "timeout_seconds": 15.0}
    else:
        raise ValueError(f"Unsupported external engine game: {game_name}")

    _EXT_WORKER_CACHE[key] = (bot, lim)
    return bot, lim


def _eval_external_pair_worker(task: dict) -> dict:
    """Windows-safe top-level multiprocessing worker for one (internal_bot vs external_anchor) series."""
    g_name = str(task["game_name"])
    game = _worker_get_game(g_name)
    int_bot, int_lim = _worker_get_internal_bot(g_name, task["int_spec"])
    ext_bot, ext_lim = _worker_get_external_bot(g_name, task["ext_spec"])

    t0 = time.perf_counter()
    before_fb = int(getattr(ext_bot, "fallback_count", 0))
    pts, ng, avg_ms = play_balanced_series(
        game,
        int_bot,
        int_lim,
        ext_bot,
        ext_lim,
        games=int(task["games"]),
        seed=int(task["seed"]),
        opening_offset=int(task.get("opening_offset", 0)),
    )
    after_fb = int(getattr(ext_bot, "fallback_count", 0))
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "p_idx": int(task["p_idx"]),
        "a_idx": int(task["a_idx"]),
        "points": float(pts),
        "games": int(ng),
        "avg_ms": float(avg_ms),
        "ext_fallbacks": after_fb - before_fb,
        "elapsed_s": elapsed,
    }


def _eval_ablation_pair_worker(task: dict) -> dict:
    """Windows-safe multiprocessing worker for controlled internal ablation (With Net vs No Net)."""
    g_name = str(task["game_name"])
    game = _worker_get_game(g_name)
    bot_a, lim_a = _worker_get_internal_bot(g_name, task["spec_a"])
    bot_b, lim_b = _worker_get_internal_bot(g_name, task["spec_b"])
    pts, ng, avg_ms = play_balanced_series(
        game,
        bot_a,
        lim_a,
        bot_b,
        lim_b,
        games=int(task["games"]),
        seed=int(task["seed"]),
        opening_offset=0,
    )
    delta_elo, delta_ci = fit_anchored_mle_elo_with_ci([(pts, ng, 0.0)], prior_elo=0.0)
    return {
        "game": g_name,
        "milestone": str(task["milestone"]),
        "pair_key": str(task["pair_key"]),
        "points": float(pts),
        "games": int(ng),
        "score_pct": round(100.0 * pts / max(1, ng), 1),
        "delta_elo": float(delta_elo),
        "delta_ci": float(delta_ci),
        "avg_ms": float(avg_ms),
    }


def _load_eval_cache(cache_path: Path | None) -> dict:
    if cache_path is None or not cache_path.is_file():
        return {"ext": {}, "abl": {}, "ttt": {}}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw.setdefault("ext", {})
            raw.setdefault("abl", {})
            raw.setdefault("ttt", {})
            return raw
    except Exception:
        pass
    return {"ext": {}, "abl": {}, "ttt": {}}


def _save_eval_cache(cache_path: Path | None, cache: dict) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(cache_path, json.dumps(cache, indent=2, ensure_ascii=False))


def _participant_uid(game_name: str, entry: dict) -> str:
    spec = entry["spec"]
    kind = str(spec["kind"])
    pure = int(bool(spec.get("pure_neural", False)))
    d = spec.get("pvs_depth")
    c = spec.get("pvs_candidates")
    w_path = entry.get("weight_path")
    if w_path and Path(w_path).is_file():
        return f"{game_name}:{kind}:pure={pure}:d={d}:c={c}:sha={_file_sha256(Path(w_path))}"
    return f"{game_name}:{kind}:d={d}:c={c}"


def _build_internal_roster(
    milestones_dir: Path,
    game_name: str,
    gomoku_pvs_depth: int = 6,
    gomoku_pvs_candidates: int = 12,
    pure_neural: bool = False,
) -> list[dict]:
    """Build the internal participant roster (4 baselines incl. C++17 PVS+Heuristic + all frozen milestones)."""
    m_dirs = discover_milestone_dirs(milestones_dir)
    if game_name == "gomoku":
        pvs_d, pvs_c = int(gomoku_pvs_depth), int(gomoku_pvs_candidates)
    elif game_name == "xiangqi":
        pvs_d, pvs_c = 4, 16
    else:
        pvs_d, pvs_c = 9, 9

    az_prefix = "Gumbel+PureResNet" if pure_neural else "Gumbel+ResNet"
    pvs_prefix = "C++17 PVS+PureNNUE" if pure_neural else "C++17 PVS+NNUE"

    roster: list[dict] = [
        {
            "label": "Anchor: MCTS Standard + Random (64 sims)",
            "kind": "anchor_rand",
            "milestone": "anchor",
            "spec": {"kind": "rand", "milestone_dir": None},
        },
        {
            "label": "Anchor: MCTS ProgBias + Heuristic (64 sims)",
            "kind": "anchor_pb",
            "milestone": "anchor",
            "spec": {"kind": "pb", "milestone_dir": None},
        },
        {
            "label": "Anchor: Python Alpha-Beta + Heuristic",
            "kind": "anchor_ab",
            "milestone": "anchor",
            "spec": {"kind": "ab", "milestone_dir": None},
        },
        {
            "label": "Baseline: C++17 PVS + Heuristic (No NNUE)",
            "kind": "anchor_pvs_heur",
            "milestone": "anchor",
            "spec": {"kind": "pvs_heur", "milestone_dir": None, "pvs_depth": pvs_d, "pvs_candidates": pvs_c},
        },
    ]
    for md in m_dirs:
        r_pt, n_pt = milestone_weight_paths(md, game_name)
        if r_pt.is_file():
            roster.append(
                {
                    "label": f"{az_prefix} @ {md.name}",
                    "kind": "az",
                    "milestone": md.name,
                    "spec": {"kind": "az", "milestone_dir": str(md.resolve()), "pure_neural": pure_neural},
                    "weight_path": str(r_pt.resolve()),
                }
            )
        if n_pt.is_file():
            roster.append(
                {
                    "label": f"{pvs_prefix} @ {md.name}",
                    "kind": "pvs",
                    "milestone": md.name,
                    "spec": {
                        "kind": "pvs",
                        "milestone_dir": str(md.resolve()),
                        "pvs_depth": pvs_d,
                        "pvs_candidates": pvs_c,
                        "pure_neural": pure_neural,
                    },
                    "weight_path": str(n_pt.resolve()),
                }
            )
    return roster


def _evaluate_ttt_oracle(
    milestones_dir: Path,
    internal_bt_map: dict[tuple[str, str], float],
    games_vs_oracle: int = 6,
    seed: int = 22000,
    pure_neural: bool = False,
    eval_cache: dict | None = None,
) -> list[dict]:
    """Verify every Tic-Tac-Toe participant exhaustively against the Exact Minimax Game-Theoretic Oracle."""
    game = make_game("tic_tac_toe")
    roster = _build_internal_roster(milestones_dir, "tic_tac_toe", pure_neural=pure_neural)
    anchors = _build_anchors(game, fast_live=False)
    exact_oracle_bot = MinimaxAgent(
        game,
        max_candidates=9,
        alpha_beta=True,
        pvs=False,
        quiescence=False,
        eval_mode="heuristic",
        use_cpp=False,
    )
    exact_oracle_lim = {"depth": 9, "timeout_seconds": 15.0}

    ttt_cache = eval_cache.setdefault("ttt", {}) if eval_cache is not None else {}
    results: list[dict] = []

    for idx, entry in enumerate(roster):
        spec = entry["spec"]
        kind = spec["kind"]
        uid = _participant_uid("tic_tac_toe", entry)
        ck = f"{uid}|g={games_vs_oracle}|s={seed}"

        if ck in ttt_cache:
            c = ttt_cache[ck]
            losses_x = int(c["losses_x"])
            losses_o = int(c["losses_o"])
            total_losses = int(c["total_losses"])
            decisions = int(c["decisions"])
            never_loses = bool(c["never_loses"])
            pts = float(c["pts"])
            ng = int(c["ng"])
            avg_ms = float(c["avg_ms"])
        else:
            if kind in ("rand", "pb", "ab"):
                bot, lim, _ = anchors[kind]
            elif kind == "pvs_heur":
                bot = MinimaxAgent(
                    game,
                    max_candidates=9,
                    alpha_beta=True,
                    pvs=True,
                    quiescence=True,
                    eval_mode="heuristic",
                    use_cpp=True,
                )
                lim = {"depth": 9, "timeout_seconds": 15.0}
            else:
                az_bot, az_lim, pvs_bot, pvs_lim = _build_sota_bots(
                    game, Path(spec["milestone_dir"]), fast_live=False, pure_neural=pure_neural
                )
                bot, lim = (az_bot, az_lim) if kind == "az" else (pvs_bot, pvs_lim)

            ver = verify_policy_against_all_replies(bot, lim, seed=42, game=game)
            pts, ng, avg_ms = play_balanced_series(
                game,
                bot,
                lim,
                exact_oracle_bot,
                exact_oracle_lim,
                games=games_vs_oracle,
                seed=seed + 31,
            )
            sides = ver["sides"]
            losses_x = int(sides["X"]["terminal_losses"])
            losses_o = int(sides["O"]["terminal_losses"])
            total_losses = int(ver["total_terminal_losses"])
            decisions = int(ver["total_bot_decisions"])
            never_loses = bool(ver["never_loses"])
            ttt_cache[ck] = {
                "losses_x": losses_x,
                "losses_o": losses_o,
                "total_losses": total_losses,
                "decisions": decisions,
                "never_loses": never_loses,
                "pts": round(float(pts), 4),
                "ng": int(ng),
                "avg_ms": float(avg_ms),
            }

        int_bt = internal_bt_map.get(("tic_tac_toe", entry["label"]))

        results.append(
            {
                "game": "tic_tac_toe",
                "participant": entry["label"],
                "kind": entry["kind"],
                "milestone": entry["milestone"],
                "internal_bt_elo": int_bt,
                "external_elo": None,
                "external_elo_ci95": None,
                "external_points": round(pts, 2),
                "external_games": ng,
                "external_score_pct": round(100.0 * pts / max(1, ng), 1),
                "avg_ms_per_move": avg_ms,
                "oracle_losses": total_losses,
                "oracle_losses_x": losses_x,
                "oracle_losses_o": losses_o,
                "oracle_decisions": decisions,
                "never_loses": never_loses,
                "anchor_breakdown": f"Oracle(X={losses_x},O={losses_o},Total={total_losses}); vsMinimax9={pts:.1f}/{ng}",
            }
        )

    clear_resnet_cache()
    clear_nnue_cache()
    return results


def _evaluate_game_external(
    game_name: str,
    milestones_dir: Path,
    ext_anchors: list[dict],
    internal_bt_map: dict[tuple[str, str], float],
    games_per_anchor: int = 6,
    jobs: int = 4,
    seed: int = 22000,
    gomoku_pvs_depth: int = 6,
    gomoku_pvs_candidates: int = 12,
    pure_neural: bool = False,
    eval_cache: dict | None = None,
) -> tuple[list[dict], dict[tuple[int, int], tuple[float, int]]]:
    """Run all internal roster engines vs official external anchors in parallel (paired seeds/openings + SHA-256 cache)."""
    roster = _build_internal_roster(
        milestones_dir,
        game_name,
        gomoku_pvs_depth=gomoku_pvs_depth,
        gomoku_pvs_candidates=gomoku_pvs_candidates,
        pure_neural=pure_neural,
    )
    ext_cache = eval_cache.setdefault("ext", {}) if eval_cache is not None else {}
    pair_scores: dict[tuple[int, int], tuple[float, int]] = {}
    ms_accum: dict[int, list[float]] = {i: [] for i in range(len(roster))}
    tasks: list[dict] = []
    cached_hits = 0

    for p_idx, entry in enumerate(roster):
        uid = _participant_uid(game_name, entry)
        for a_idx, anc in enumerate(ext_anchors):
            pair_seed = seed + a_idx * 997
            ck = f"{uid}|{anc['id']}|{anc['official_elo']:.1f}|g={games_per_anchor}|mt={anc['movetime_ms']}|s={pair_seed}"
            if ck in ext_cache:
                c = ext_cache[ck]
                pair_scores[(p_idx, a_idx)] = (float(c["points"]), int(c["games"]))
                ms_accum[p_idx].append(float(c["avg_ms"]))
                cached_hits += 1
            else:
                tasks.append(
                    {
                        "game_name": game_name,
                        "p_idx": p_idx,
                        "a_idx": a_idx,
                        "cache_key": ck,
                        "int_spec": entry["spec"],
                        "ext_spec": anc,
                        "games": games_per_anchor,
                        # Paired Common Random Numbers & identical balanced openings across all participants
                        "seed": pair_seed,
                        "opening_offset": 0,
                    }
                )

    total_tasks = len(tasks)
    total_games = total_tasks * games_per_anchor
    print(
        f"\n[{game_name.upper()}] External Elo Calibration: "
        f"{len(roster)} engines x {len(ext_anchors)} anchors | "
        f"cache_hits={cached_hits}, to_play={total_tasks} pairings ({total_games} games, jobs={jobs})",
        flush=True,
    )

    total_fallbacks = 0
    done = 0
    t_start = time.perf_counter()

    def _record_res(res: dict, ck: str) -> None:
        nonlocal total_fallbacks, done
        pair_scores[(res["p_idx"], res["a_idx"])] = (res["points"], res["games"])
        ms_accum[res["p_idx"]].append(res["avg_ms"])
        total_fallbacks += res["ext_fallbacks"]
        if res["ext_fallbacks"] == 0:
            ext_cache[ck] = {
                "points": float(res["points"]),
                "games": int(res["games"]),
                "avg_ms": float(res["avg_ms"]),
            }
        done += 1

    if total_tasks > 0:
        if jobs <= 1:
            try:
                for t in tasks:
                    res = _eval_external_pair_worker(t)
                    _record_res(res, t["cache_key"])
                    if done % max(1, len(ext_anchors)) == 0 or done == total_tasks:
                        el = time.perf_counter() - t_start
                        print(f"  [{game_name.upper()}] {done}/{total_tasks} pairings ({el:.1f}s)", flush=True)
            finally:
                _cleanup_ext_worker_cache()
        else:
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                fut_map = {ex.submit(_eval_external_pair_worker, t): t["cache_key"] for t in tasks}
                for fut in as_completed(fut_map):
                    res = fut.result()
                    _record_res(res, fut_map[fut])
                    if done % max(1, len(ext_anchors)) == 0 or done == total_tasks:
                        el = time.perf_counter() - t_start
                        print(
                            f"  [{game_name.upper()}] {done}/{total_tasks} pairings ({el:.1f}s, "
                            f"ext_fallbacks={total_fallbacks})",
                            flush=True,
                        )

    rows: list[dict] = []
    for p_idx, entry in enumerate(roster):
        obs: list[tuple[float, int, float]] = []
        breakdown_parts: list[str] = []
        total_pts = 0.0
        total_g = 0
        for a_idx, anc in enumerate(ext_anchors):
            pts, ng = pair_scores[(p_idx, a_idx)]
            obs.append((pts, ng, float(anc["official_elo"])))
            total_pts += pts
            total_g += ng
            breakdown_parts.append(f"{anc['short_label']}={pts:.1f}/{ng}")

        ext_elo, ext_ci = fit_anchored_mle_elo_with_ci(obs)
        is_saturated = (total_pts <= 1e-9) or (total_pts >= total_g - 1e-9)
        avg_ms = round(sum(ms_accum[p_idx]) / max(1, len(ms_accum[p_idx])), 1)
        int_bt = internal_bt_map.get((game_name, entry["label"]))
        rows.append(
            {
                "p_idx": p_idx,
                "game": game_name,
                "participant": entry["label"],
                "kind": entry["kind"],
                "milestone": entry["milestone"],
                "internal_bt_elo": int_bt,
                "external_elo": ext_elo,
                "external_elo_ci95": ext_ci,
                "is_saturated": is_saturated,
                "external_points": round(total_pts, 2),
                "external_games": total_g,
                "external_score_pct": round(100.0 * total_pts / max(1, total_g), 1),
                "avg_ms_per_move": avg_ms,
                "oracle_losses": "",
                "anchor_breakdown": "; ".join(breakdown_parts),
            }
        )

    return rows, pair_scores


def _evaluate_neural_ablation(
    game_name: str,
    milestones_dir: Path,
    gomoku_pvs_depth: int = 6,
    gomoku_pvs_candidates: int = 12,
    ablation_games: int = 12,
    jobs: int = 4,
    seed: int = 33000,
    pure_neural: bool = False,
    eval_cache: dict | None = None,
) -> dict[tuple[str, str], dict]:
    """Run controlled head-to-head neural ablations (With Learned Network vs No Network, SHA-256 cached)."""
    m_dirs = discover_milestone_dirs(milestones_dir)
    if game_name == "gomoku":
        pvs_d, pvs_c = int(gomoku_pvs_depth), int(gomoku_pvs_candidates)
    elif game_name == "xiangqi":
        pvs_d, pvs_c = 4, 16
    else:
        pvs_d, pvs_c = 9, 9

    spec_rand = {"kind": "rand", "milestone_dir": None}
    spec_pb = {"kind": "pb", "milestone_dir": None}
    spec_pvs_heur = {"kind": "pvs_heur", "milestone_dir": None, "pvs_depth": pvs_d, "pvs_candidates": pvs_c}

    abl_cache = eval_cache.setdefault("abl", {}) if eval_cache is not None else {}
    out: dict[tuple[str, str], dict] = {}
    tasks: list[dict] = []
    cached_hits = 0
    pure_int = int(bool(pure_neural))

    def _enqueue_or_hit(milestone_name: str, pair_key: str, spec_a: dict, spec_b: dict, uid_a: str, uid_b: str, s_val: int):
        nonlocal cached_hits
        ck = f"{game_name}|{pair_key}|{uid_a}|vs|{uid_b}|g={ablation_games}|s={s_val}"
        if ck in abl_cache:
            rec = dict(abl_cache[ck])
            rec["milestone"] = milestone_name
            out[(milestone_name, pair_key)] = rec
            cached_hits += 1
        else:
            tasks.append(
                {
                    "game_name": game_name,
                    "milestone": milestone_name,
                    "pair_key": pair_key,
                    "cache_key": ck,
                    "spec_a": spec_a,
                    "spec_b": spec_b,
                    "games": ablation_games,
                    "seed": s_val,
                }
            )

    for md in m_dirs:
        r_pt, n_pt = milestone_weight_paths(md, game_name)
        m_str = str(md.resolve())
        if r_pt.is_file():
            spec_az = {"kind": "az", "milestone_dir": m_str, "pure_neural": pure_neural}
            uid_az = f"az:pure={pure_int}:sha={_file_sha256(r_pt)}"
            _enqueue_or_hit(md.name, "az_vs_pb", spec_az, spec_pb, uid_az, "pb", seed + 101)
            _enqueue_or_hit(md.name, "az_vs_rand", spec_az, spec_rand, uid_az, "rand", seed + 202)
        if n_pt.is_file():
            spec_pvs = {
                "kind": "pvs",
                "milestone_dir": m_str,
                "pvs_depth": pvs_d,
                "pvs_candidates": pvs_c,
                "pure_neural": pure_neural,
            }
            uid_pvs = f"pvs:pure={pure_int}:d={pvs_d}:c={pvs_c}:sha={_file_sha256(n_pt)}"
            uid_heur = f"pvs_heur:d={pvs_d}:c={pvs_c}"
            _enqueue_or_hit(md.name, "pvs_vs_heur", spec_pvs, spec_pvs_heur, uid_pvs, uid_heur, seed + 303)

    if not tasks:
        if cached_hits > 0:
            print(f"\n[{game_name.upper()}] Controlled Neural Ablation: all {cached_hits} series loaded from cache.", flush=True)
        return out

    print(
        f"\n[{game_name.upper()}] Controlled Neural Ablation: "
        f"cache_hits={cached_hits}, to_play={len(tasks)} series x {ablation_games} games "
        f"= {len(tasks) * ablation_games} games (jobs={jobs})",
        flush=True,
    )
    t0 = time.perf_counter()
    if jobs <= 1:
        for t in tasks:
            res = _eval_ablation_pair_worker(t)
            out[(res["milestone"], res["pair_key"])] = res
            abl_cache[t["cache_key"]] = dict(res)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            fut_map = {ex.submit(_eval_ablation_pair_worker, t): t["cache_key"] for t in tasks}
            for fut in as_completed(fut_map):
                res = fut.result()
                out[(res["milestone"], res["pair_key"])] = res
                abl_cache[fut_map[fut]] = dict(res)
    print(f"  [{game_name.upper()}] Controlled Ablation complete in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def export_external_elo_reports(
    out_dir: Path,
    gomoku_anchors: list[dict],
    gomoku_rows: list[dict],
    gomoku_matrix: dict[tuple[int, int], tuple[float, int]],
    gomoku_ablation: dict[tuple[str, str], dict],
    xiangqi_probe: dict | None,
    xiangqi_anchors: list[dict],
    xiangqi_rows: list[dict],
    xiangqi_matrix: dict[tuple[int, int], tuple[float, int]],
    xiangqi_ablation: dict[tuple[str, str], dict],
    ttt_rows: list[dict],
    games_per_anchor: int,
    gomoku_movetime_ms: int,
    xiangqi_movetime_ms: int,
    gomoku_pvs_depth: int,
    gomoku_pvs_candidates: int,
) -> tuple[Path, Path]:
    """Export `external_elo_summary.csv` and publication-grade `external_elo_table.md`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = gomoku_rows + xiangqi_rows + ttt_rows

    # 1. CSV Export
    csv_path = out_dir / "external_elo_summary.csv"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for r in all_rows:
        out_r = {k: ("" if r.get(k) is None else r.get(k, "")) for k in CSV_FIELDS}
        writer.writerow(out_r)
    _atomic_write_text(csv_path, buf.getvalue())

    # 2. Markdown Report
    md: list[str] = [
        "# External Elo Calibration & Controlled Neural Ablation Benchmark",
        "",
    ]

    # Executive Summary: Controlled Neural Network Ablation (Learned Network vs No Network)
    def _find_row(rows: list[dict], kind: str, milestone: str | None = None) -> dict | None:
        for r in rows:
            if r["kind"] == kind and (milestone is None or r["milestone"] == milestone):
                return r
        return None

    def _latest_tag(rows: list[dict], kind: str | None = None) -> str | None:
        tags = sorted(
            {
                r["milestone"]
                for r in rows
                if r["milestone"] != "anchor" and (kind is None or r["kind"] == kind)
            },
            key=parse_milestone_hours,
        )
        return tags[-1] if tags else None

    headline_lines: list[str] = []
    if ttt_rows:
        ttt_tag = _latest_tag(ttt_rows, "az")
        ttt_pb = _find_row(ttt_rows, "anchor_pb")
        ttt_az = _find_row(ttt_rows, "az", ttt_tag) if ttt_tag else None
        if ttt_pb and ttt_az:
            headline_lines.append(
                f"| MCTS — Tic-Tac-Toe (3x3) | MCTS ProgBias+Heur (64 sims) | {ttt_az['participant']} | "
                f"Exhaustive Oracle | `{ttt_pb['oracle_losses']}` losses → **`{ttt_az['oracle_losses']}` losses** | **Nash Optimal** |"
            )

    for g_label, scale_lbl, rows, abl in (
        ("Gomoku (15x15)", "Gomocup Elo", gomoku_rows, gomoku_ablation),
        ("Xiangqi (9x10)", "Fairy-SF Elo", xiangqi_rows, xiangqi_ablation),
    ):
        if not rows:
            continue
        az_tag = _latest_tag(rows, "az")
        r_pb = _find_row(rows, "anchor_pb")
        r_az = _find_row(rows, "az", az_tag) if az_tag else None
        if r_pb and r_az and az_tag:
            a_pb = abl.get((az_tag, "az_vs_pb"))
            h2h = (
                f"**{a_pb['points']:.1f}/{a_pb['games']} ({a_pb['score_pct']:.1f}%)** (`{a_pb['delta_elo']:+.1f}` Elo)"
                if a_pb
                else "-"
            )
            ext_d = r_az["external_elo"] - r_pb["external_elo"]
            headline_lines.append(
                f"| MCTS — {g_label} | MCTS ProgBias+Heur (64 sims) | {r_az['participant']} | "
                f"{h2h} | {r_pb['external_elo']:.1f} → **{r_az['external_elo']:.1f}** ({scale_lbl}) | **{ext_d:+.1f} Elo** |"
            )
        pvs_tag = _latest_tag(rows, "pvs")
        r_ph = _find_row(rows, "anchor_pvs_heur")
        r_pvs = _find_row(rows, "pvs", pvs_tag) if pvs_tag else None
        if r_ph and r_pvs and pvs_tag:
            a_pvs = abl.get((pvs_tag, "pvs_vs_heur"))
            h2h = (
                f"**{a_pvs['points']:.1f}/{a_pvs['games']} ({a_pvs['score_pct']:.1f}%)** (`{a_pvs['delta_elo']:+.1f}` Elo)"
                if a_pvs
                else "-"
            )
            ext_d = r_pvs["external_elo"] - r_ph["external_elo"]
            headline_lines.append(
                f"| C++17 PVS — {g_label} | C++17 PVS+Heuristic (No NNUE) | {r_pvs['participant']} | "
                f"{h2h} | {r_ph['external_elo']:.1f} → **{r_pvs['external_elo']:.1f}** ({scale_lbl}) | **{ext_d:+.1f} Elo** |"
            )

    if headline_lines:
        md.extend(
            [
                "## Executive Summary: Controlled Neural Network Ablation (Learned Network vs. No Network)",
                "",
                "### A. Peak Checkpoint Impact (Same Search Algorithm & Budget, Turning Learned Network OFF vs. ON)",
                "",
                "| Search Family & Game | Baseline (No Learned Network) | Learned Network Model | Direct Head-to-Head (12 games) | External Elo (No Net → Learned) | Δ External Elo |",
                "| :--- | :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        md.extend(headline_lines)
        md.append("")

    for g_label, abl in (("Gomoku (15x15)", gomoku_ablation), ("Xiangqi (9x10)", xiangqi_ablation)):
        if not abl:
            continue
        tags = sorted({m for (m, _) in abl.keys()}, key=parse_milestone_hours)
        md.extend(
            [
                f"### B. {g_label} — Milestone Progression (`0h → {tags[-1]}`) vs. Non-Neural Baselines (12 Side-Balanced Games)",
                "",
                "| Milestone | `Gumbel+ResNet` vs `MCTS+Random` | `Gumbel+ResNet` vs `MCTS+Heuristic` | `C++17 PVS+NNUE` vs `C++17 PVS+Heuristic (No NNUE)` |",
                "| :---: | :---: | :---: | :---: |",
            ]
        )
        for tag in tags:
            a_r = abl.get((tag, "az_vs_rand"))
            a_p = abl.get((tag, "az_vs_pb"))
            a_v = abl.get((tag, "pvs_vs_heur"))
            s_r = f"{a_r['points']:.1f}/{a_r['games']} ({a_r['score_pct']:.1f}%, `{a_r['delta_elo']:+.0f}`)" if a_r else "-"
            s_p = f"{a_p['points']:.1f}/{a_p['games']} ({a_p['score_pct']:.1f}%, `{a_p['delta_elo']:+.0f}`)" if a_p else "-"
            s_v = f"**{a_v['points']:.1f}/{a_v['games']}** ({a_v['score_pct']:.1f}%, `{a_v['delta_elo']:+.0f}`)" if a_v else "-"
            md.append(f"| `{tag}` | {s_r} | {s_p} | {s_v} |")
        md.append("")

    md.extend(
        [
            "## Calibration Methodology & Official Anchors",
            "",
            f"- **Side-balanced paired evaluation:** `{games_per_anchor}` games per external anchor across 6 balanced 2-ply openings (`3` as Player 1 + `3` as Player 2) using **Common Random Numbers (paired seeds & openings)** across all participants to minimize Monte Carlo variance.",
            f"- **Internal PVS search budget:** Gomoku `C++17 PVS` (`Baseline: Heuristic` & `NNUE`) at `depth={gomoku_pvs_depth}, max_candidates={gomoku_pvs_candidates}` (~100 ms/move, fair time match vs Gomocup `200 ms/turn`); Xiangqi `C++17 PVS` at `depth=4, max_candidates=16` (~55 ms/move vs Fairy-Stockfish `100 ms/move`).",
            f"- **External engine time control:** Gomocup `{gomoku_movetime_ms} ms/turn` (`INFO time_left 600000`, strictly alternating `BOARD` order); Fairy-Stockfish 14 `{xiangqi_movetime_ms} ms/move` (`Threads=1`, `Hash=32`).",
            "- **Rating estimator:** Exact 1D Maximum-Likelihood Elo (`fit_anchored_mle_elo_with_ci`) against fixed official anchor ratings, with asymptotic 95% Fisher-information confidence interval (`± CI95`).",
            "- **Internal Elo comparison:** Loaded directly from `cross_milestone_elo.md` (Joint Bradley-Terry MLE anchored at `1000.0` = `MCTS Standard + Random 64 sims`).",
            "",
        ]
    )

    if gomoku_anchors:
        md.append("### Official Gomoku Anchors (`15x15` Freestyle, `gomocup.org/elo-ratings/`)")
        md.append("")
        md.append("| Anchor Engine | Official Gomocup Elo | Binary | Protocol |")
        md.append("| :--- | :---: | :--- | :--- |")
        for a in gomoku_anchors:
            md.append(
                f"| **{a['name']}** (`{a['id']}`) | **{a['official_elo']:.0f}** | "
                f"`{Path(a['exe_path']).name}` | Gomocup Pipe (`rule 0`, `{gomoku_movetime_ms}ms`, `time_left=600s`) |"
            )
        md.append("")

    if xiangqi_probe and xiangqi_anchors:
        md.append("### Official Xiangqi Anchors (`9x10`, Fairy-Stockfish 14 `UCI_Variant=xiangqi`)")
        md.append("")
        md.append(
            f"- **Binary:** `{Path(xiangqi_probe['exe_path']).name}` (`{xiangqi_probe['engine_id']}`), "
            f"`UCI_Elo` range `[{xiangqi_probe['min_elo']}, {xiangqi_probe['max_elo']}]`, "
            f"`rank_base={xiangqi_probe['rank_base']}`, `Threads=1`, `Hash=32`, `movetime={xiangqi_movetime_ms}ms`."
        )
        md.append(
            "- **UCI_Elo Ladder:** "
            + ", ".join(f"`{int(round(a['official_elo']))}`" for a in xiangqi_anchors)
        )
        md.append("")

    def _append_game_section(
        title: str,
        scale_label: str,
        rows: list[dict],
        anchors: list[dict],
        matrix: dict[tuple[int, int], tuple[float, int]],
    ) -> None:
        if not rows:
            return
        md.append(f"## {title}")
        md.append("")
        md.append(f"### 1. Ranked Standings — Internal BT Elo vs. Official {scale_label}")
        md.append("")
        md.append(
            f"| Rank | Participant | Internal BT Elo | Official {scale_label} (±95% CI) | "
            "External Score | Score % | Avg ms/move |"
        )
        md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

        ranked = sorted(
            rows,
            key=lambda r: (r["external_elo"], r["external_points"], r["internal_bt_elo"] or 0.0),
            reverse=True,
        )
        for rank, r in enumerate(ranked, start=1):
            int_str = f"{r['internal_bt_elo']:.1f}" if r["internal_bt_elo"] is not None else "-"
            sat_note = " *" if r.get("is_saturated") else ""
            ext_str = f"**{r['external_elo']:.1f}** ± {r['external_elo_ci95']:.1f}{sat_note}"
            md.append(
                f"| #{rank} | {r['participant']} | {int_str} | {ext_str} | "
                f"{r['external_points']:.1f} / {r['external_games']} | {r['external_score_pct']:.1f}% | "
                f"{r['avg_ms_per_move']:.1f} |"
            )
        if any(r.get("is_saturated") for r in ranked):
            md.append("")
            md.append("> `*` Indicates a 0% or 100% raw score against the anchor ladder (regularized by a weak 0.5-game draw prior).")
        md.append("")

        # Milestone progression table (0h -> 6h)
        m_tags = sorted(
            {r["milestone"] for r in rows if r["milestone"] != "anchor"},
            key=parse_milestone_hours,
        )
        if m_tags:
            by_mk = {(r["milestone"], r["kind"]): r for r in rows}
            md.append(f"### 2. Milestone Progression (`0h → {m_tags[-1]}`) in Official {scale_label}")
            md.append("")
            md.append(
                "| Milestone | `Gumbel+ResNet` Internal BT | `Gumbel+ResNet` External Elo | "
                "`C++17 PVS+NNUE` Internal BT | `C++17 PVS+NNUE` External Elo |"
            )
            md.append("| :---: | :---: | :---: | :---: | :---: |")
            for tag in m_tags:
                raz = by_mk.get((tag, "az"))
                rpvs = by_mk.get((tag, "pvs"))
                az_i = f"{raz['internal_bt_elo']:.1f}" if (raz and raz["internal_bt_elo"] is not None) else "-"
                az_e = f"**{raz['external_elo']:.1f}** ± {raz['external_elo_ci95']:.1f} ({raz['external_score_pct']:.1f}%)" if raz else "-"
                pvs_i = f"{rpvs['internal_bt_elo']:.1f}" if (rpvs and rpvs["internal_bt_elo"] is not None) else "-"
                pvs_e = f"**{rpvs['external_elo']:.1f}** ± {rpvs['external_elo_ci95']:.1f} ({rpvs['external_score_pct']:.1f}%)" if rpvs else "-"
                md.append(f"| `{tag}` | {az_i} | {az_e} | {pvs_i} | {pvs_e} |")
            md.append("")

        # Head-to-head matrix against every external anchor
        md.append("### 3. Head-to-Head Score Matrix vs. Each Official External Anchor")
        md.append("")
        hdr_cols = " | ".join(f"{a['short_label']} ({a['official_elo']:.0f})" for a in anchors)
        sep_cols = " | ".join(":---:" for _ in anchors)
        md.append(f"| Participant | {hdr_cols} | Total | External Elo |")
        md.append(f"| :--- | {sep_cols} | :---: | :---: |")
        for r in ranked:
            p_idx = r["p_idx"]
            cells = []
            for a_idx in range(len(anchors)):
                pts, ng = matrix[(p_idx, a_idx)]
                cells.append(f"{pts:.1f}/{ng}")
            md.append(
                f"| {r['participant']} | {' | '.join(cells)} | "
                f"{r['external_points']:.1f}/{r['external_games']} | **{r['external_elo']:.1f}** |"
            )
        md.append("")

    _append_game_section("Gomoku (15x15 Freestyle)", "Gomocup Elo", gomoku_rows, gomoku_anchors, gomoku_matrix)
    _append_game_section("Xiangqi (9x10)", "Fairy-SF UCI Elo", xiangqi_rows, xiangqi_anchors, xiangqi_matrix)

    if ttt_rows:
        md.append("## Tic-Tac-Toe (3x3) — Exact Minimax Game-Theoretic Oracle Verification")
        md.append("")
        md.append(
            "> 3x3 Tic-Tac-Toe is strongly solved (exact Nash equilibrium = draw). External ground truth is "
            "exhaustive adversarial verification (`verify_policy_against_all_replies`) over all legal opponent replies as both `X` and `O`."
        )
        md.append("")
        md.append(
            "| Participant | Internal BT Elo | Oracle Losses (X / O / Total) | Nash Optimal (Never Loses) | "
            "vs Exact Minimax (d=9) | Avg ms/move |"
        )
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        ttt_sorted = sorted(
            ttt_rows,
            key=lambda r: (r["oracle_losses"], -(r["internal_bt_elo"] or 0.0)),
        )
        for r in ttt_sorted:
            int_str = f"{r['internal_bt_elo']:.1f}" if r["internal_bt_elo"] is not None else "-"
            opt_str = "YES (0 losses)" if r["never_loses"] else f"NO ({r['oracle_losses']} losses)"
            losses_str = f"{r['oracle_losses_x']} / {r['oracle_losses_o']} / **{r['oracle_losses']}**"
            md.append(
                f"| {r['participant']} | {int_str} | {losses_str} | {opt_str} | "
                f"{r['external_points']:.1f} / {r['external_games']} ({r['external_score_pct']:.0f}%) | "
                f"{r['avg_ms_per_move']:.1f} |"
            )
        md.append("")

    md_path = out_dir / "external_elo_table.md"
    _atomic_write_text(md_path, "\n".join(md))
    return csv_path, md_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="External Elo Calibration Benchmark against Official Engines")
    parser.add_argument(
        "--milestones-dir",
        type=str,
        default="runs/league_rl_6h_final/milestones",
        help="Directory containing frozen milestone subdirectories (0h, 0.5h, ...).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/league_rl_6h_final",
        help="Directory where external_elo_summary.csv and external_elo_table.md will be written.",
    )
    parser.add_argument(
        "--external-dir",
        type=str,
        default="runs/external_engines",
        help="Gitignored cache directory for downloaded Fairy-Stockfish and Gomocup binaries.",
    )
    parser.add_argument(
        "--games",
        type=str,
        default="all",
        help="Comma-separated games to evaluate: all, tic_tac_toe, gomoku, xiangqi.",
    )
    parser.add_argument(
        "--games-per-anchor",
        type=int,
        default=6,
        help="Side-balanced games per (internal engine, external anchor) pairing (default: 6).",
    )
    parser.add_argument(
        "--gomoku-movetime-ms",
        type=int,
        default=200,
        help="Think time per turn in ms for official Gomocup engines (default: 200; ensures SlowRenju/Wine full search).",
    )
    parser.add_argument(
        "--xiangqi-movetime-ms",
        type=int,
        default=100,
        help="Think time per move in ms for Fairy-Stockfish 14 UCI (default: 100).",
    )
    parser.add_argument(
        "--ext-movetime-ms",
        type=int,
        default=None,
        help="Optional override setting both Gomocup and Fairy-Stockfish move time in ms.",
    )
    parser.add_argument(
        "--gomoku-pvs-depth",
        type=int,
        default=6,
        help="Search depth for Gomoku C++17 PVS (Heuristic baseline & NNUE milestones, default: 6).",
    )
    parser.add_argument(
        "--gomoku-pvs-candidates",
        type=int,
        default=12,
        help="Candidate move cap for Gomoku C++17 PVS (Heuristic baseline & NNUE milestones, default: 12).",
    )
    parser.add_argument(
        "--ablation-games",
        type=int,
        default=12,
        help="Side-balanced games per controlled internal ablation pairing (default: 12).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Parallel worker processes (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=22000,
        help="Deterministic base RNG seed.",
    )
    parser.add_argument(
        "--pure-neural",
        action="store_true",
        help="Evaluate PVS+PureNNUE (0%% heuristic leaf eval) and Gumbel+PureResNet (0%% heuristic prior).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent SHA-256 incremental evaluation cache (`external_eval_cache.json`).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Download and self-test Fairy-Stockfish 14 + official Gomocup engines, then exit.",
    )
    return parser.parse_args(argv)


def parse_args_wrapper():
    return parse_args(None)


def main(argv=None) -> int:
    args = parse_args(argv)
    milestones_dir = Path(args.milestones_dir)
    out_dir = Path(args.output_dir)
    ext_dir = Path(args.external_dir)
    pure_neural = bool(args.pure_neural)
    cache_path = None if args.no_cache else (out_dir / "external_eval_cache.json")
    eval_cache = _load_eval_cache(cache_path)

    if args.games.strip().lower() == "all":
        selected_games = ["gomoku", "xiangqi", "tic_tac_toe"]
    else:
        selected_games = [g.strip().lower() for g in args.games.split(",") if g.strip()]

    gomoku_movetime_ms = int(args.ext_movetime_ms) if args.ext_movetime_ms is not None else int(args.gomoku_movetime_ms)
    xiangqi_movetime_ms = int(args.ext_movetime_ms) if args.ext_movetime_ms is not None else int(args.xiangqi_movetime_ms)

    gomoku_anchors: list[dict] = []
    xiangqi_probe: dict | None = None
    xiangqi_anchors: list[dict] = []

    if "gomoku" in selected_games or args.smoke_test:
        print("=== Preparing Official Gomocup Engines ===", flush=True)
        gomoku_anchors = ensure_and_verify_gomocup_engines(ext_dir, movetime_ms=gomoku_movetime_ms)
        for a in gomoku_anchors:
            a["movetime_ms"] = gomoku_movetime_ms
            a["short_label"] = a["id"]
        print(
            f"[Gomoku] Selected {len(gomoku_anchors)} verified official anchors: "
            + ", ".join(f"{a['name']} ({a['official_elo']:.0f})" for a in gomoku_anchors),
            flush=True,
        )
        if len(gomoku_anchors) < 5:
            print(
                f"ERROR: Only {len(gomoku_anchors)} Gomocup engines passed Windows x64 self-test (minimum 5 required).",
                file=sys.stderr,
                flush=True,
            )
            return 2

    if "xiangqi" in selected_games or args.smoke_test:
        print("\n=== Preparing Official Fairy-Stockfish 14 (Xiangqi) ===", flush=True)
        sf_exe = ensure_fairy_stockfish(ext_dir)
        xiangqi_probe = probe_fairy_stockfish(sf_exe)
        print(
            f"[Xiangqi] Verified {xiangqi_probe['engine_id']} | "
            f"UCI_Elo=[{xiangqi_probe['min_elo']}, {xiangqi_probe['max_elo']}] | "
            f"rank_base={xiangqi_probe['rank_base']} | probe_move={xiangqi_probe['probe_move']} | "
            f"ladder={xiangqi_probe['uci_elo_ladder']}",
            flush=True,
        )
        for elo in xiangqi_probe["uci_elo_ladder"]:
            xiangqi_anchors.append(
                {
                    "id": f"FSF_{elo}",
                    "name": f"Fairy-Stockfish 14 (UCI_Elo {elo})",
                    "short_label": f"FSF-{elo}",
                    "official_elo": float(elo),
                    "exe_path": xiangqi_probe["exe_path"],
                    "rank_base": int(xiangqi_probe["rank_base"]),
                    "movetime_ms": xiangqi_movetime_ms,
                }
            )

    if args.smoke_test:
        print("\n[SMOKE TEST] All official external engines verified successfully.", flush=True)
        return 0

    internal_bt_map = _parse_internal_bt_elos(out_dir / "cross_milestone_elo.md")
    if not internal_bt_map:
        internal_bt_map = _parse_internal_bt_elos(milestones_dir.parent / "cross_milestone_elo.md")

    gomoku_rows: list[dict] = []
    gomoku_matrix: dict[tuple[int, int], tuple[float, int]] = {}
    gomoku_ablation: dict[tuple[str, str], dict] = {}
    xiangqi_rows: list[dict] = []
    xiangqi_matrix: dict[tuple[int, int], tuple[float, int]] = {}
    xiangqi_ablation: dict[tuple[str, str], dict] = {}
    ttt_rows: list[dict] = []

    t_all = time.perf_counter()

    if "gomoku" in selected_games:
        gomoku_ablation = _evaluate_neural_ablation(
            "gomoku",
            milestones_dir,
            gomoku_pvs_depth=args.gomoku_pvs_depth,
            gomoku_pvs_candidates=args.gomoku_pvs_candidates,
            ablation_games=args.ablation_games,
            jobs=args.jobs,
            seed=args.seed + 10000,
            pure_neural=pure_neural,
            eval_cache=eval_cache,
        )
        _save_eval_cache(cache_path, eval_cache)
        gomoku_rows, gomoku_matrix = _evaluate_game_external(
            "gomoku",
            milestones_dir,
            gomoku_anchors,
            internal_bt_map,
            games_per_anchor=args.games_per_anchor,
            jobs=args.jobs,
            seed=args.seed,
            gomoku_pvs_depth=args.gomoku_pvs_depth,
            gomoku_pvs_candidates=args.gomoku_pvs_candidates,
            pure_neural=pure_neural,
            eval_cache=eval_cache,
        )
        _save_eval_cache(cache_path, eval_cache)

    if "xiangqi" in selected_games:
        xiangqi_ablation = _evaluate_neural_ablation(
            "xiangqi",
            milestones_dir,
            gomoku_pvs_depth=args.gomoku_pvs_depth,
            gomoku_pvs_candidates=args.gomoku_pvs_candidates,
            ablation_games=args.ablation_games,
            jobs=args.jobs,
            seed=args.seed + 60000,
            pure_neural=pure_neural,
            eval_cache=eval_cache,
        )
        _save_eval_cache(cache_path, eval_cache)
        xiangqi_rows, xiangqi_matrix = _evaluate_game_external(
            "xiangqi",
            milestones_dir,
            xiangqi_anchors,
            internal_bt_map,
            games_per_anchor=args.games_per_anchor,
            jobs=args.jobs,
            seed=args.seed + 50000,
            gomoku_pvs_depth=args.gomoku_pvs_depth,
            gomoku_pvs_candidates=args.gomoku_pvs_candidates,
            pure_neural=pure_neural,
            eval_cache=eval_cache,
        )
        _save_eval_cache(cache_path, eval_cache)

    if "tic_tac_toe" in selected_games:
        print("\n[TIC_TAC_TOE] Running Exact Minimax Game-Theoretic Oracle Verification...", flush=True)
        ttt_rows = _evaluate_ttt_oracle(
            milestones_dir,
            internal_bt_map,
            games_vs_oracle=args.games_per_anchor,
            seed=args.seed + 90000,
            pure_neural=pure_neural,
            eval_cache=eval_cache,
        )
        _save_eval_cache(cache_path, eval_cache)
        print(f"[TIC_TAC_TOE] Verified {len(ttt_rows)} participants.", flush=True)

    csv_path, md_path = export_external_elo_reports(
        out_dir=out_dir,
        gomoku_anchors=gomoku_anchors,
        gomoku_rows=gomoku_rows,
        gomoku_matrix=gomoku_matrix,
        gomoku_ablation=gomoku_ablation,
        xiangqi_probe=xiangqi_probe,
        xiangqi_anchors=xiangqi_anchors,
        xiangqi_rows=xiangqi_rows,
        xiangqi_matrix=xiangqi_matrix,
        xiangqi_ablation=xiangqi_ablation,
        ttt_rows=ttt_rows,
        games_per_anchor=args.games_per_anchor,
        gomoku_movetime_ms=gomoku_movetime_ms,
        xiangqi_movetime_ms=xiangqi_movetime_ms,
        gomoku_pvs_depth=args.gomoku_pvs_depth,
        gomoku_pvs_candidates=args.gomoku_pvs_candidates,
    )
    elapsed_min = (time.perf_counter() - t_all) / 60.0
    print(f"\nCompleted External Elo Calibration in {elapsed_min:.2f} min.", flush=True)
    print(f"  CSV: {csv_path}", flush=True)
    print(f"  MD : {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
