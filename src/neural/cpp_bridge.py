"""ctypes bridge to the native C++17 PVS + Quiescence + SOTA NNUE engine."""

import ctypes
from pathlib import Path
import platform

from src.contracts import Decision
from src.neural.nnue import default_nnue_path

GAME_IDS = {
    "tic_tac_toe": 0,
    "gomoku": 1,
    "xiangqi": 2,
}

_LIB = None
_LIB_CHECKED = False


def _shared_lib_path() -> Path:
    ext = ".dll" if platform.system() == "Windows" else (".dylib" if platform.system() == "Darwin" else ".so")
    return Path(__file__).resolve().parent / f"cpp_engine{ext}"


def get_cpp_lib():
    global _LIB, _LIB_CHECKED
    if _LIB_CHECKED:
        return _LIB
    _LIB_CHECKED = True
    lib_path = _shared_lib_path()
    if not lib_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.cpp_load_nnue.argtypes = [ctypes.c_int, ctypes.c_char_p]
        lib.cpp_load_nnue.restype = ctypes.c_int

        lib.cpp_eval_nnue.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
        lib.cpp_eval_nnue.restype = ctypes.c_float

        if hasattr(lib, "cpp_eval_nnue_raw"):
            lib.cpp_eval_nnue_raw.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
            lib.cpp_eval_nnue_raw.restype = ctypes.c_float

        if hasattr(lib, "cpp_compute_zobrist"):
            lib.cpp_compute_zobrist.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
            lib.cpp_compute_zobrist.restype = ctypes.c_uint64

        if hasattr(lib, "cpp_clear_nnue_cache"):
            lib.cpp_clear_nnue_cache.argtypes = []
            lib.cpp_clear_nnue_cache.restype = None

        lib.cpp_pvs_search.argtypes = [
            ctypes.c_int,                    # game_id
            ctypes.POINTER(ctypes.c_int8),   # board_in
            ctypes.c_int,                    # to_move
            ctypes.POINTER(ctypes.c_int),    # last_move_in
            ctypes.c_int,                    # halfmove_clock
            ctypes.c_int,                    # max_halfmoves
            ctypes.POINTER(ctypes.c_uint64), # history_in
            ctypes.c_int,                    # history_len
            ctypes.c_int,                    # max_depth
            ctypes.c_int,                    # max_candidates
            ctypes.c_int,                    # radius
            ctypes.c_int,                    # alpha_beta
            ctypes.c_int,                    # pvs
            ctypes.c_int,                    # quiescence
            ctypes.c_int,                    # iterative_deepening
            ctypes.c_int,                    # eval_mode
            ctypes.c_double,                 # timeout_seconds
            ctypes.POINTER(ctypes.c_int),    # out_cand_moves
            ctypes.POINTER(ctypes.c_int64),  # out_cand_scores
            ctypes.POINTER(ctypes.c_int),    # out_num_cands
            ctypes.POINTER(ctypes.c_int64),  # out_nodes
            ctypes.POINTER(ctypes.c_int64),  # out_cutoffs
            ctypes.POINTER(ctypes.c_int),    # out_completed_depth
        ]
        lib.cpp_pvs_search.restype = ctypes.c_int
        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def cpp_clear_nnue_cache():
    if _LIB is not None and hasattr(_LIB, "cpp_clear_nnue_cache"):
        _LIB.cpp_clear_nnue_cache()


def reload_cpp_lib():
    global _LIB, _LIB_CHECKED
    cpp_clear_nnue_cache()
    _LIB = None
    _LIB_CHECKED = False
    lib = get_cpp_lib()
    if lib is not None and hasattr(lib, "cpp_clear_nnue_cache"):
        lib.cpp_clear_nnue_cache()
    return lib


def cpp_eval_nnue_state(game_name: str, state, weights_path: str | Path | None = None) -> float | None:
    lib = get_cpp_lib()
    if lib is None or game_name not in GAME_IDS:
        return None
    gid = GAME_IDS[game_name]
    w_path = Path(weights_path) if weights_path is not None else default_nnue_path(game_name)
    if not w_path.is_file():
        from src.neural.nnue import get_nnue
        ev = get_nnue(game_name)
        ev.save(w_path)
    if not lib.cpp_load_nnue(gid, str(w_path).encode("utf-8")):
        return None
    b_len = len(state.board)
    b_arr = (ctypes.c_int8 * b_len)(*state.board)
    return float(lib.cpp_eval_nnue(gid, b_arr, int(state.to_move)))


def cpp_eval_nnue_raw_state(game_name: str, state, weights_path: str | Path | None = None) -> float | None:
    lib = get_cpp_lib()
    if lib is None or game_name not in GAME_IDS or not hasattr(lib, "cpp_eval_nnue_raw"):
        return None
    gid = GAME_IDS[game_name]
    w_path = Path(weights_path) if weights_path is not None else default_nnue_path(game_name)
    if not w_path.is_file():
        from src.neural.nnue import get_nnue
        ev = get_nnue(game_name)
        ev.save(w_path)
    if not lib.cpp_load_nnue(gid, str(w_path).encode("utf-8")):
        return None
    b_len = len(state.board)
    b_arr = (ctypes.c_int8 * b_len)(*state.board)
    return float(lib.cpp_eval_nnue_raw(gid, b_arr, int(state.to_move)))


def cpp_compute_zobrist(game_name: str, state) -> int | None:
    lib = get_cpp_lib()
    if lib is None or game_name not in GAME_IDS or not hasattr(lib, "cpp_compute_zobrist"):
        return None
    gid = GAME_IDS[game_name]
    b_len = len(state.board)
    b_arr = (ctypes.c_int8 * b_len)(*state.board)
    return int(lib.cpp_compute_zobrist(gid, b_arr, int(state.to_move)))


def cpp_search_move(
    game,
    state,
    legal_moves: list,
    max_depth: int,
    timeout_seconds: float,
    max_candidates: int,
    radius: int,
    alpha_beta: bool,
    pvs: bool,
    quiescence: bool,
    iterative_deepening: bool,
    eval_mode: str,
    nnue_weights,
    rng,
) -> Decision | None:
    lib = get_cpp_lib()
    if lib is None or game.name not in GAME_IDS:
        return None

    gid = GAME_IDS[game.name]
    eval_flag = 2 if eval_mode == "pure_nnue" else (1 if eval_mode == "nnue" else 0)
    if eval_flag in (1, 2):
        w_path = Path(nnue_weights) if nnue_weights is not None else default_nnue_path(game.name)
        if eval_flag == 2 and not w_path.is_file():
            raise FileNotFoundError(f"Pure NNUE checkpoint not found: {w_path}")
        if not w_path.is_file():
            from src.neural.nnue import get_nnue
            get_nnue(game.name).save(w_path)
        loaded = lib.cpp_load_nnue(gid, str(w_path).encode("utf-8"))
        if eval_flag == 2 and not loaded:
            raise ValueError(f"Could not load pure NNUE checkpoint: {w_path}")

    b_len = len(state.board)
    b_arr = (ctypes.c_int8 * b_len)(*state.board)

    last_ptr = None
    if state.last_move is not None:
        lm = list(state.last_move)
        while len(lm) < 4:
            lm.append(0)
        last_arr = (ctypes.c_int * 4)(*lm[:4])
        last_ptr = last_arr

    is_xq = game.name == "xiangqi"
    hist = getattr(state, "history", ()) if is_xq else ()
    if hist:
        hist_len = len(hist)
        hist_arr = (ctypes.c_uint64 * hist_len)(*hist)
        hist_ptr = hist_arr
    else:
        hist_len = 0
        hist_ptr = None

    out_cand_moves = (ctypes.c_int * (256 * 4))()
    out_cand_scores = (ctypes.c_int64 * 256)()
    out_num_cands = ctypes.c_int(0)
    out_nodes = ctypes.c_int64(0)
    out_cutoffs = ctypes.c_int64(0)
    out_completed_depth = ctypes.c_int(1)

    ok = lib.cpp_pvs_search(
        gid,
        b_arr,
        int(state.to_move),
        last_ptr,
        int(getattr(state, "halfmove_clock", 0)),
        int(getattr(game, "max_halfmoves", 120)),
        hist_ptr,
        hist_len,
        int(max_depth),
        int(max_candidates),
        int(radius),
        1 if alpha_beta else 0,
        1 if pvs else 0,
        1 if quiescence else 0,
        1 if iterative_deepening else 0,
        eval_flag,
        float(timeout_seconds),
        out_cand_moves,
        out_cand_scores,
        ctypes.byref(out_num_cands),
        ctypes.byref(out_nodes),
        ctypes.byref(out_cutoffs),
        ctypes.byref(out_completed_depth),
    )
    if not ok or out_num_cands.value <= 0:
        return None

    legal_set = set(legal_moves)
    scored = []
    for i in range(out_num_cands.value):
        if is_xq:
            mv = (
                int(out_cand_moves[i * 4 + 0]),
                int(out_cand_moves[i * 4 + 1]),
                int(out_cand_moves[i * 4 + 2]),
                int(out_cand_moves[i * 4 + 3]),
            )
        else:
            mv = (int(out_cand_moves[i * 4 + 0]), int(out_cand_moves[i * 4 + 1]))
        if mv in legal_set:
            scored.append((int(out_cand_scores[i]), mv))

    if not scored:
        return None

    best = max(v for v, _ in scored)
    tied_best = sorted([mv for v, mv in scored if v == best])
    chosen = rng.choice(tied_best)
    is_small = getattr(game, "size", None) == 3
    return Decision(chosen, {
        "nodes": int(out_nodes.value),
        "cutoffs": int(out_cutoffs.value),
        "depth": int(out_completed_depth.value),
        "alpha_beta": alpha_beta,
        "pvs": pvs,
        "quiescence": quiescence,
        "eval_mode": eval_mode,
        "backend": "cpp17",
        "use_tt": True,
        "iterative_deepening": iterative_deepening,
        "candidate_limit": None if is_small else max_candidates,
        "candidates": [{"move": mv, "score": sc} for sc, mv in scored],
    })


def make_pure_nnue_pvs_agent(
    game,
    max_candidates: int = 16,
    quiescence: bool = True,
    nnue_weights=None,
    radius: int = 2,
):
    """Construct a C++17 PVS agent with pure NNUE leaf evaluation."""
    from src.strategies.minimax import MinimaxAgent

    bot = MinimaxAgent(
        game,
        max_candidates=max_candidates,
        radius=radius,
        alpha_beta=True,
        pvs=True,
        quiescence=quiescence,
        eval_mode="pure_nnue",
        nnue_weights=nnue_weights,
        use_cpp=True,
    )
    return bot
