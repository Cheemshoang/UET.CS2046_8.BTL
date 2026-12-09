import importlib
import inspect
import json
import math
import pkgutil
import platform
import random
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import src.strategies
from src.games.registry import create_game
from src.neural.nnue import WEIGHTS_DIR
from src.reporting.export import export_report
from src.simulation.config import strategy_class
from src.strategies.mcts import ROLLOUT_POLICIES, UCT_VARIANTS

BUILTIN_STRATEGIES = {
    "minimax": "src.strategies.minimax:MinimaxAgent",
    "pvs_nnue": "src.strategies.minimax:MinimaxAgent",
    "mcts": "src.strategies.mcts:MCTSAgent",
    "random": "src.strategies.random_agent:RandomAgent",
}


def discover_strategies() -> dict[str, str]:
    """Scan `src/strategies/*.py` dynamically and return a map of key -> `module:Class`."""
    discovered = dict(BUILTIN_STRATEGIES)
    known_paths = set(discovered.values())
    try:
        strat_dir = Path(src.strategies.__file__).resolve().parent
        for module_info in sorted(pkgutil.iter_modules([str(strat_dir)]), key=lambda m: m.name):
            if module_info.name.startswith("_"):
                continue
            mod_full = f"src.strategies.{module_info.name}"
            try:
                mod = importlib.import_module(mod_full)
            except Exception:
                continue
            for attr_name, obj in inspect.getmembers(mod, inspect.isclass):
                if obj.__module__ != mod_full or attr_name.startswith("_"):
                    continue
                if callable(getattr(obj, "select_move", None)):
                    import_path = f"{mod_full}:{attr_name}"
                    if import_path in known_paths:
                        continue
                    key = module_info.name if module_info.name not in discovered else f"{module_info.name}:{attr_name}"
                    discovered[key] = import_path
                    known_paths.add(import_path)
    except Exception:
        pass
    return discovered


STRATEGY_MAP = discover_strategies()


def _sanitize_json_value(obj):
    if isinstance(obj, float):
        if math.isnan(obj):
            return 0.0
        if math.isinf(obj):
            return 1e9 if obj > 0 else -1e9
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _build_player_spec(spec: dict, game_name: str, default_label: str) -> dict:
    if not isinstance(spec, dict):
        spec = {}
    strategies = discover_strategies()
    kind = spec.get("type", "bot")
    strat_key = spec.get("strategy", "minimax")
    if strat_key == "external" or kind == "external":
        kind = "external"
        strat_path = "external:ExternalAgent"
    else:
        strat_path = strategies.get(strat_key, strat_key)

    name = spec.get("name") or (
        "Human"
        if kind == "human"
        else ("External Agent" if kind == "external" else (
            f"PVS + Pure NNUE ({default_label})" if strat_key == "pvs_nnue"
            else f"{strat_key.upper()} ({default_label})"))
    )
    params = dict(spec.get("params", {}))
    budget = dict(spec.get("budget", {}))
    budget.setdefault("timeout_seconds", 5.0 if game_name == "xiangqi" else 10.0)

    if strat_path.endswith(":MinimaxAgent"):
        if strat_key == "pvs_nnue":
            params.update(alpha_beta=True, pvs=True, quiescence=True,
                          eval_mode="pure_nnue", use_cpp=True)
        pvs_flag = strat_key == "pvs_nnue" or bool(spec.get("pvs", params.get("pvs", False)))
        default_depth = 9 if game_name == "tic_tac_toe" else (4 if pvs_flag else 2)
        raw_depth = int(spec.get("depth", budget.get("depth", default_depth)))
        max_allowed = 6 if pvs_flag else 4
        if game_name in ("gomoku", "xiangqi") and raw_depth > max_allowed:
            raw_depth = default_depth
        budget["depth"] = max(1, raw_depth)
        params.setdefault("alpha_beta", bool(spec.get("alpha_beta", True)))
        params.setdefault("pvs", pvs_flag)
        params.setdefault("quiescence", bool(spec.get("quiescence", pvs_flag)))
        params.setdefault("eval_mode", str(spec.get("eval_mode", "heuristic")))
        params.setdefault("use_tt", bool(spec.get("use_tt", game_name == "xiangqi" or pvs_flag)))
        params.setdefault("iterative_deepening", bool(spec.get("iterative_deepening", game_name != "tic_tac_toe")))
        params.setdefault("max_candidates", int(spec.get("max_candidates", 12 if game_name == "xiangqi" else 8)))
        if params["eval_mode"] == "pure_nnue":
            short = "ttt" if game_name == "tic_tac_toe" else game_name
            params.setdefault("nnue_weights", str(WEIGHTS_DIR / "pure_rl" / f"nnue_{short}.nnue"))
            params.setdefault("use_cpp", True)
            params.setdefault("radius", 1)
            if "max_candidates" not in spec and "max_candidates" not in spec.get("params", {}):
                params["max_candidates"] = 16 if game_name == "xiangqi" else 8
    elif strat_path.endswith(":MCTSAgent"):
        default_iters = 1000 if game_name == "tic_tac_toe" else (300 if game_name == "gomoku" else 120)
        raw_iters = int(spec.get("iterations", budget.get("iterations", default_iters)))
        if raw_iters <= 9 and "iterations" not in budget and game_name != "tic_tac_toe":
            raw_iters = default_iters
        if game_name == "xiangqi" and raw_iters > 400 and "iterations" not in budget:
            raw_iters = 150
        budget["iterations"] = max(1, raw_iters)
        params.setdefault("c", float(spec.get("c", 1.4)))
        params.setdefault("rollout_policy", str(spec.get("rollout_policy", "heuristic" if game_name == "xiangqi" else "random")))
        params.setdefault("uct_variant", str(spec.get("uct_variant", "standard")))
        params.setdefault("tree_policy", str(spec.get("tree_policy", "all")))
        if game_name == "xiangqi":
            params.setdefault("max_rollout_steps", int(spec.get("max_rollout_steps", 36)))

    return {
        "type": kind,
        "name": str(name),
        "strategy": strat_path,
        "params": params,
        "budget": budget,
    }


class LiveSession:
    def __init__(self, payload: dict):
        self.id = uuid.uuid4().hex[:10]
        self.lock = threading.Lock()
        game_name = payload.get("game", "tic_tac_toe")
        if isinstance(game_name, dict):
            game_cfg = dict(game_name)
            game_name = game_cfg.get("name", "tic_tac_toe")
        else:
            if game_name == "tic_tac_toe":
                game_cfg = {"name": "tic_tac_toe", "size": 3, "connect": 3}
            elif game_name == "gomoku":
                game_cfg = {"name": "gomoku", "size": 15, "connect": 5}
            elif game_name == "xiangqi":
                game_cfg = {"name": "xiangqi"}
            else:
                raise ValueError(f"Unsupported game: {game_name}")

        self.game_config = game_cfg
        self.game = create_game(game_cfg)
        self.mode = payload.get("mode", "pve")
        if self.mode not in ("pve", "pvp", "eve"):
            raise ValueError("mode must be pve, pvp, or eve")

        self.seed = int(payload.get("seed", 42))
        self.rng = random.Random(self.seed)
        self.human_side = int(payload.get("human_side", 1))
        if self.human_side not in (1, -1):
            raise ValueError("human_side must be 1 or -1")

        raw_players = payload.get("players")
        if isinstance(raw_players, list) and len(raw_players) == 2:
            p0 = _build_player_spec(raw_players[0], game_name, "P1")
            p1 = _build_player_spec(raw_players[1], game_name, "P2")
        else:
            bot_cfg = payload.get("bot", {})
            bot2_cfg = payload.get("bot2", bot_cfg)
            if self.mode == "pvp":
                p0 = _build_player_spec({"type": "human", "name": "Player 1"}, game_name, "P1")
                p1 = _build_player_spec({"type": "human", "name": "Player 2"}, game_name, "P2")
            elif self.mode == "pve":
                if self.human_side == 1:
                    p0 = _build_player_spec({"type": "human", "name": "Human"}, game_name, "P1")
                    p1 = _build_player_spec(bot_cfg, game_name, "Bot")
                else:
                    p0 = _build_player_spec(bot_cfg, game_name, "Bot")
                    p1 = _build_player_spec({"type": "human", "name": "Human"}, game_name, "P2")
            else:
                p0 = _build_player_spec(bot_cfg, game_name, "Bot 1")
                p1 = _build_player_spec(bot2_cfg, game_name, "Bot 2")

        self.players = [p0, p1]
        self.bots = [None, None]
        for idx, p in enumerate(self.players):
            if p["type"] == "bot":
                cls = strategy_class(p["strategy"])
                self.bots[idx] = cls(game=self.game, **p["params"])

        self.state = self.game.initial_state()
        self.state_history = []
        self.moves = []
        self.result = None
        self.reason = "normal"
        self.error = None

        auto_reply = payload.get("auto_reply", True)
        if auto_reply and self.mode == "pve" and self.state.to_move != self.human_side:
            next_idx = 0 if self.state.to_move == 1 else 1
            if self.players[next_idx]["type"] == "bot":
                self.step_bot()

    def apply_human_move(self, move_coords, auto_reply=True):
        if not isinstance(move_coords, (list, tuple)):
            raise ValueError("move must be a coordinate list")
        move = tuple(int(v) for v in move_coords)
        if self.result is not None or self.game.outcome(self.state) is not None:
            raise ValueError("Game has already ended")
        side_idx = 0 if self.state.to_move == 1 else 1
        if self.players[side_idx]["type"] != "human":
            raise ValueError("Current turn belongs to a bot, not a human player")
        next_state = self.game.apply_move(self.state, move)
        self.state_history.append(self.state)
        self.moves.append({
            "move": list(move),
            "player": self.state.to_move,
            "elapsed_ms": 0.0,
            "think_ms": 0.0,
            "metrics": {"human": True, "player_name": self.players[side_idx]["name"]},
        })
        self.state = next_state
        self.result = self.game.outcome(self.state)
        if auto_reply and self.result is None and self.mode == "pve":
            next_side_idx = 0 if self.state.to_move == 1 else 1
            if self.players[next_side_idx]["type"] == "bot":
                self.step_bot()

    def apply_external_action(
        self,
        move_coords,
        metrics: dict | None = None,
        think_ms: float = 0.0,
        turn_id: int | None = None,
        auto_reply: bool = True,
    ):
        """Apply a move sent by an external C++/Rust/LLM agent via HTTP POST `/act`."""
        if turn_id is not None and int(turn_id) != len(self.moves):
            raise RuntimeError(f"Turn ID mismatch: expected {len(self.moves)}, got {turn_id}")
        if not isinstance(move_coords, (list, tuple)):
            raise ValueError("move must be a coordinate list")
        move = tuple(int(v) for v in move_coords)
        if self.result is not None or self.game.outcome(self.state) is not None:
            raise ValueError("Game has already ended")

        if metrics is None:
            metrics = {}
        if not isinstance(metrics, dict):
            raise ValueError("metrics must be a JSON object")
        json.dumps(metrics, allow_nan=False)

        next_state = self.game.apply_move(self.state, move)
        self.state_history.append(self.state)
        t_ms = round(float(think_ms), 3) if think_ms else 0.0
        self.moves.append({
            "move": list(move),
            "player": self.state.to_move,
            "elapsed_ms": t_ms,
            "think_ms": t_ms,
            "metrics": metrics,
        })
        self.state = next_state
        self.result = self.game.outcome(self.state)

        if auto_reply and self.result is None:
            next_side_idx = 0 if self.state.to_move == 1 else 1
            if self.players[next_side_idx]["type"] == "bot" and self.mode == "pve":
                self.step_bot()

    def step_bot(self):
        if self.result is not None or self.game.outcome(self.state) is not None:
            self.result = self.game.outcome(self.state)
            return
        side_idx = 0 if self.state.to_move == 1 else 1
        player = self.players[side_idx]
        if player["type"] != "bot":
            raise ValueError(f"Current turn belongs to a {player['type']} player, awaiting input")
        bot = self.bots[side_idx]
        if bot is None:
            cls = strategy_class(player["strategy"])
            bot = cls(game=self.game, **player["params"])
            self.bots[side_idx] = bot

        legal = self.game.legal_moves(self.state)
        t0 = time.perf_counter()
        turn_rng = random.Random(self.rng.getrandbits(64))
        decision = bot.select_move(self.state, legal, player["budget"], turn_rng)
        think_ms = round((time.perf_counter() - t0) * 1000, 3)
        next_state = self.game.apply_move(self.state, decision.move)
        self.state_history.append(self.state)
        self.moves.append({
            "move": list(decision.move),
            "player": self.state.to_move,
            "elapsed_ms": think_ms,
            "think_ms": think_ms,
            "metrics": decision.metrics,
        })
        self.state = next_state
        self.result = self.game.outcome(self.state)

    def undo_move(self):
        if not self.moves or not self.state_history:
            return
        steps = 1
        if self.mode == "pve" and len(self.moves) >= 2:
            last_side = 0 if self.moves[-1]["player"] == 1 else 1
            prev_side = 0 if self.moves[-2]["player"] == 1 else 1
            if self.players[last_side]["type"] != "human" and self.players[prev_side]["type"] == "human":
                steps = 2
        for _ in range(min(steps, len(self.moves))):
            self.moves.pop()
            self.state = self.state_history.pop()
        self.result = self.game.outcome(self.state)
        self.reason = "normal"
        self.error = None

    def observation(self) -> dict:
        """Compact observation payload for external C++/Rust/LLM agents via GET `/observe`."""
        legal = [list(m) for m in self.game.legal_moves(self.state)] if self.result is None else []
        side_idx = 0 if self.state.to_move == 1 else 1
        return {
            "id": self.id,
            "game": self.game_config,
            "mode": self.mode,
            "turn_id": len(self.moves),
            "to_move": self.state.to_move,
            "active_player": self.players[side_idx],
            "board": list(self.state.board),
            "last_move": list(self.state.last_move) if self.state.last_move else None,
            "halfmove_clock": self.state.halfmove_clock,
            "legal_moves": legal,
            "is_terminal": self.result is not None,
            "result": self.result,
            "reason": self.reason if self.result is not None else "in_progress",
        }

    def to_match_record(self) -> dict:
        return {
            "schema_version": 1,
            "game": self.game_config,
            "seed": self.seed,
            "players": [
                {
                    "name": p["name"],
                    "strategy": p["strategy"],
                    "params": p["params"],
                    "budget": p["budget"],
                }
                for p in self.players
            ],
            "player_order": [0, 1],
            "moves": self.moves,
            "result": self.result,
            "reason": self.reason if self.result is not None else "in_progress",
            "error": self.error,
            "winning_line": [list(pt) for pt in self.game.winning_line(self.state)],
            "final_board": list(self.state.board),
        }

    def snapshot(self) -> dict:
        legal = [list(m) for m in self.game.legal_moves(self.state)] if self.result is None else []
        last_turn = self.moves[-1] if self.moves else None
        return {
            "id": self.id,
            "game": self.game_config,
            "mode": self.mode,
            "seed": self.seed,
            "human_side": self.human_side,
            "players": self.players,
            "turn_id": len(self.moves),
            "board": list(self.state.board),
            "to_move": self.state.to_move,
            "last_move": list(self.state.last_move) if self.state.last_move else None,
            "legal_moves": legal,
            "moves": self.moves,
            "result": self.result,
            "reason": self.reason if self.result is not None else "in_progress",
            "winning_line": [list(pt) for pt in self.game.winning_line(self.state)],
            "last_metrics": last_turn["metrics"] if last_turn else {},
        }


LIVE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bot Arena · Live Demo (PvE / PvP / EvE)</title>
<style>/* REPORT_CSS */
.live-setup { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 8px; margin-bottom: 10px; }
.live-setup label, .bot-card-grid label { display: grid; gap: 3px; font-size: 10.5px; color: var(--muted); }
.bot-card-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; margin-top: 8px; padding-top: 8px; border-top: 1px solid #232c3d; }
.bot-card-grid label.full-span { grid-column: 1 / -1; }
.bot-card-grid select, .bot-card-grid input[type=number] { font-size: 11px; padding: 4px 6px; width: 100%; }
.human-badge { margin-top: 8px; padding: 8px; border-radius: 6px; background: var(--accent-dim); border: 1px dashed rgba(245, 184, 81, 0.4); color: var(--accent); font-size: 11px; text-align: center; }
.candidate-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin: 10px 0 6px; flex-wrap: wrap; }
.candidate-toolbar h3 { margin: 0; }
.candidate-toolbar select { font-size: 10.5px; padding: 3px 7px; }
.board-cell.interactive { cursor: pointer; }
.board-cell.interactive:hover { filter: brightness(1.08); }
.x-node { position: absolute; width: 7.5%; aspect-ratio: 1; transform: translate(-50%, -50%); border-radius: 50%; cursor: pointer; z-index: 2; }
.x-node.target-hint { background: rgba(45, 212, 191, 0.38); border: 2px solid var(--teal); box-shadow: 0 0 8px rgba(45, 212, 191, 0.5); }
.x-piece.selected { outline: 3px solid var(--teal); outline-offset: 2px; }
.match-controls.live-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
</style>
</head>
<body>
<main class="arena">
  <div class="board-column">
    <header class="match-bar panel">
      <span class="arena-icon" aria-label="Bot Arena">♜</span>
      <strong>Live Demo Arena</strong>
      <div class="toolbar-actions">
        <button id="flip-board" type="button">⇅ Flip</button>
      </div>
      <span id="status" class="status" role="status" aria-live="polite">Ready</span>
    </header>
    <section class="board-panel panel" aria-label="Live game board">
      <div class="board-heading"><span id="game-label">3×3 Tic-tac-toe</span><span id="board-position">Ply 0</span></div>
      <div class="board-arena-row">
        <div class="eval-bar-wrap" id="eval-bar-wrap" aria-label="Position evaluation advantage">
          <span id="eval-top-label" class="eval-pct top">50%</span>
          <div class="eval-track">
            <div id="eval-fill-top" class="eval-fill-top" style="height:50%"></div>
            <div class="eval-midline"></div>
            <div class="eval-fill-bottom"></div>
          </div>
          <span id="eval-bottom-label" class="eval-pct bottom">50%</span>
        </div>
        <div class="board-stage" id="board-stage"><div id="ranks" class="ranks" aria-hidden="true"></div><div id="board" class="board-grid" role="group" aria-label="Game board"></div><div id="files" class="files" aria-hidden="true"></div></div>
      </div>
      <p id="rules" class="muted board-rules">Click board to make a move in PvE/PvP, or press Step/Auto in EvE.</p>
    </section>
  </div>
  <aside class="info-panel">
    <section class="panel controls-panel">
      <div class="panel-heading"><h1>Live Match Configuration</h1><button id="new-game" class="primary">New Match</button></div>
      <div class="live-setup">
        <label>Game<select id="cfg-game"><option value="tic_tac_toe">3×3 Tic-tac-toe</option><option value="gomoku">15×15 Gomoku</option><option value="xiangqi">9×10 Xiangqi</option></select></label>
        <label>Mode<select id="cfg-mode"><option value="pve">PvE (Human vs Bot)</option><option value="eve">EvE (Bot vs Bot)</option><option value="pvp">PvP (2 Humans)</option></select></label>
        <label id="wrap-human-side">Human Side<select id="cfg-side"><option value="1">First (Black / Red)</option><option value="-1">Second (White / Black)</option></select></label>
      </div>
      <div class="match-controls live-5">
        <button id="btn-step" class="primary">› Step Bot</button>
        <button id="btn-auto">▶ Auto EvE</button>
        <button id="btn-pause">Ⅱ Pause</button>
        <button id="btn-undo">↶ Undo</button>
        <button id="btn-export">↧ Export HTML</button>
      </div>
      <p id="error" class="error" hidden></p>
    </section>
    <section class="panel metrics-panel">
      <div class="panel-heading"><h2>Players &amp; Root Candidate Stats</h2><span class="chip" id="think-chip">Live AI</span></div>
      <div class="players">
        <div class="player-card" id="card-p0">
          <div class="player-title"><strong id="player-black">Player 1</strong><span id="side-black" class="side-tag">BLACK</span></div>
          <p id="config-black" class="player-meta"></p>
          <div id="human-badge-0" class="human-badge" hidden>Human Player · Click board to move</div>
          <div id="bot-controls-0" class="bot-card-grid">
            <label class="full-span">Bot 1 Strategy<select id="p0-strategy" class="strat-select"><option value="minimax">Minimax / Alpha-Beta</option><option value="pvs_nnue">PVS + Pure NNUE</option><option value="mcts">MCTS + UCT</option><option value="random">Random Baseline</option><option value="external">External HTTP Agent</option></select></label>
            <label>Depth / Iters<input id="p0-budget" type="number" value="9" min="1" max="50000"></label>
            <label id="p0-search-wrap">Minimax search<select id="p0-search"><option value="alpha_beta">Alpha-Beta</option><option value="no_ab">Plain Minimax</option><option value="pvs">PVS + Quiescence</option></select></label>
            <label id="p0-c-wrap">UCT c<select id="p0-c"><option value="1.4" selected>1.4</option><option value="0.5">0.5</option><option value="1.0">1.0</option><option value="2.0">2.0</option></select></label>
            <label id="p0-rollout-wrap">Rollout / Leaf<select id="p0-rollout"><option value="nnue">NNUE Leaf</option><option value="heuristic" selected>Heuristic</option><option value="random">Random</option></select></label>
            <label id="p0-variant-wrap">UCT Variant<select id="p0-variant"><option value="standard" selected>standard</option><option value="no_sqrt">no_sqrt</option><option value="no_log">no_log</option></select></label>
            <label id="p0-tree-wrap">Tree policy<select id="p0-tree"><option value="all" selected>All legal moves</option><option value="heuristic">Heuristic candidates</option></select></label>
          </div>
        </div>
        <div class="player-card" id="card-p1">
          <div class="player-title"><strong id="player-white">Player 2</strong><span id="side-white" class="side-tag">WHITE</span></div>
          <p id="config-white" class="player-meta"></p>
          <div id="human-badge-1" class="human-badge" hidden>Human Player · Click board to move</div>
          <div id="bot-controls-1" class="bot-card-grid">
            <label class="full-span">Bot 2 Strategy<select id="p1-strategy" class="strat-select"><option value="minimax">Minimax / Alpha-Beta</option><option value="pvs_nnue">PVS + Pure NNUE</option><option value="mcts" selected>MCTS + UCT</option><option value="random">Random Baseline</option><option value="external">External HTTP Agent</option></select></label>
            <label>Depth / Iters<input id="p1-budget" type="number" value="1000" min="1" max="50000"></label>
            <label id="p1-search-wrap">Minimax search<select id="p1-search"><option value="alpha_beta">Alpha-Beta</option><option value="no_ab">Plain Minimax</option><option value="pvs">PVS + Quiescence</option></select></label>
            <label id="p1-c-wrap">UCT c<select id="p1-c"><option value="1.4" selected>1.4</option><option value="0.5">0.5</option><option value="1.0">1.0</option><option value="2.0">2.0</option></select></label>
            <label id="p1-rollout-wrap">Rollout / Leaf<select id="p1-rollout"><option value="nnue">NNUE Leaf</option><option value="heuristic" selected>Heuristic</option><option value="random">Random</option></select></label>
            <label id="p1-variant-wrap">UCT Variant<select id="p1-variant"><option value="standard" selected>standard</option><option value="no_sqrt">no_sqrt</option><option value="no_log">no_log</option></select></label>
            <label id="p1-tree-wrap">Tree policy<select id="p1-tree"><option value="all" selected>All legal moves</option><option value="heuristic">Heuristic candidates</option></select></label>
          </div>
        </div>
      </div>
      <div class="candidate-toolbar">
        <h3>Root Candidate Stats</h3>
        <select id="candidate-filter" aria-label="Inspect root candidates by bot">
          <option value="latest">Inspect: Latest Bot Move</option>
          <option value="1">Inspect: Side 1 (Black / Red)</option>
          <option value="-1">Inspect: Side 2 (White / Black)</option>
        </select>
      </div>
      <p id="search-detail" class="muted">Make a move or step the bot to inspect root candidates.</p>
      <div class="candidate-header"><span>Move</span><span id="candidate-value-label">Value</span><span>Visits (N)</span><span>Win Rate (W/N)</span></div>
      <div id="candidates" class="candidate-list"></div>
    </section>
    <section class="panel history-panel">
      <div class="panel-heading"><h2>Move History</h2><span class="muted" id="move-count">0 plies</span></div>
      <div id="history" class="history"></div>
    </section>
  </aside>
</main>
<script>
(() => {
  const $ = id => document.getElementById(id);
  const HOSHI_15 = new Set(["3,3", "3,11", "7,7", "11,3", "11,11"]);
  const XIANGQI_INFO = {
     1: ["帥", "general"],  2: ["仕", "advisor"],  3: ["相", "elephant"],  4: ["傌", "horse"],  5: ["俥", "rook"],  6: ["炮", "cannon"],  7: ["兵", "soldier"],
    "-1": ["將", "general"], "-2": ["士", "advisor"], "-3": ["象", "elephant"], "-4": ["馬", "horse"], "-5": ["車", "rook"], "-6": ["砲", "cannon"], "-7": ["卒", "soldier"],
  };
  const BUILTIN_LABELS = {
    pvs_nnue: "PVS + Pure NNUE",
    minimax: "Minimax / Alpha-Beta",
    mcts: "MCTS + UCT",
    random: "Random Baseline",
    external: "External HTTP Agent",
  };
  const ptCoord = (r, c) => `${String.fromCharCode(65 + c)}${r + 1}`;
  const coordinate = move => move.length === 4 ? `${ptCoord(move[0], move[1])}→${ptCoord(move[2], move[3])}` : ptCoord(move[0], move[1]);
  const sameMove = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => v === b[i]);
  const cell = (text, cls) => { const s = document.createElement("span"); s.textContent = text; if (cls) s.className = cls; return s; };
  let session = null, selectedFrom = null, autoTimer = null, busy = false, flipped = false;

  function scoreToWinProb(score, isMcts) {
    const val = Number(score ?? 0);
    if (isMcts) return Math.max(0.01, Math.min(0.99, val));
    if (val >= 5e8) return 0.99;
    if (val <= -5e8) return 0.01;
    return Math.max(0.01, Math.min(0.99, 0.5 + 0.49 * Math.tanh(val / 3000)));
  }

  function updateEvalBar() {
    let p1Share = 50;
    if (session && session.moves.length) {
      if (session.result === 1 || session.result === -1) {
        p1Share = session.result === 1 ? 96 : 4;
      } else if (session.result === 0) {
        p1Share = 50;
      } else {
        const lastTurn = [...session.moves].reverse().find(m => m.metrics && m.metrics.candidates && m.metrics.candidates.length);
        if (lastTurn) {
          const isMcts = lastTurn.metrics.iterations !== undefined;
          const best = [...lastTurn.metrics.candidates].sort((a, b) => isMcts ? (b.visits - a.visits) : (b.score - a.score))[0];
          const moverProb = scoreToWinProb(best.score, isMcts);
          const p1Prob = lastTurn.player === 1 ? moverProb : (1 - moverProb);
          p1Share = Math.round(p1Prob * 100);
        }
      }
    }
    const topShare = 100 - p1Share;
    $("eval-fill-top").style.height = `${topShare}%`;
    $("eval-bar-wrap").style.setProperty("--eval-top-pct", `${topShare}%`);
    $("eval-top-label").textContent = `${topShare}%`;
    $("eval-bottom-label").textContent = `${p1Share}%`;
  }

  function isHumanTurn() {
    if (!session || session.result !== null || busy) return false;
    const idx = session.to_move === 1 ? 0 : 1;
    return session.players[idx]?.type === "human";
  }

  function defaultBudgetFor(game, strategy) {
    return strategy === "mcts"
      ? (game === "tic_tac_toe" ? 1000 : (game === "gomoku" ? 300 : 120))
      : (game === "tic_tac_toe" ? 9 : (strategy === "pvs_nnue" ? 4 : 2));
  }

  function updatePlayerBudget(idx) {
    const g = $("cfg-game").value;
    const st = $(`p${idx}-strategy`).value;
    $(`p${idx}-budget`).value = defaultBudgetFor(g, st);
  }

  function syncCardVisibility() {
    const mode = $("cfg-mode").value;
    const humanSide = Number($("cfg-side").value);
    $("wrap-human-side").hidden = mode !== "pve";
    const p0Human = mode === "pvp" || (mode === "pve" && humanSide === 1);
    const p1Human = mode === "pvp" || (mode === "pve" && humanSide === -1);
    $("human-badge-0").hidden = !p0Human;
    $("bot-controls-0").hidden = p0Human;
    $("human-badge-1").hidden = !p1Human;
    $("bot-controls-1").hidden = p1Human;
    for (const idx of [0, 1]) {
      const strategy = $(`p${idx}-strategy`).value;
      $(`p${idx}-search-wrap`).hidden = strategy !== "minimax";
      for (const field of ["c", "rollout", "variant", "tree"]) {
        $(`p${idx}-${field}-wrap`).hidden = strategy !== "mcts";
      }
    }
  }

  function readBotSpec(idx) {
    const g = $("cfg-game").value;
    const st = $(`p${idx}-strategy`).value;
    const searchMode = $(`p${idx}-search`).value;
    const isPvs = st === "pvs_nnue" || (st === "minimax" && searchMode === "pvs");
    let bVal = Number($(`p${idx}-budget`).value);
    if ((st === "minimax" || st === "pvs_nnue") && g !== "tic_tac_toe" && bVal > (isPvs ? 6 : 4)) {
      bVal = isPvs ? 4 : 2;
      $(`p${idx}-budget`).value = bVal;
    } else if (st === "mcts" && bVal <= 9) {
      bVal = defaultBudgetFor(g, "mcts");
      $(`p${idx}-budget`).value = bVal;
    }
    return {
      type: st === "external" ? "external" : "bot",
      strategy: st,
      depth: bVal,
      iterations: bVal,
      alpha_beta: st === "pvs_nnue" || searchMode !== "no_ab",
      pvs: isPvs,
      quiescence: isPvs,
      eval_mode: st === "pvs_nnue" ? "pure_nnue" : "heuristic",
      c: Number($(`p${idx}-c`).value),
      rollout_policy: $(`p${idx}-rollout`).value,
      uct_variant: $(`p${idx}-variant`).value,
      tree_policy: $(`p${idx}-tree`).value,
    };
  }

  $("cfg-game").addEventListener("change", () => {
    updatePlayerBudget(0);
    updatePlayerBudget(1);
    startNewGame();
  });
  $("cfg-mode").addEventListener("change", () => { syncCardVisibility(); startNewGame(); });
  $("cfg-side").addEventListener("change", () => { syncCardVisibility(); startNewGame(); });
  for (const idx of [0, 1]) {
    $(`p${idx}-strategy`).addEventListener("change", () => { updatePlayerBudget(idx); startNewGame(); });
    for (const field of ["budget", "search", "c", "rollout", "variant", "tree"]) {
      $(`p${idx}-${field}`).addEventListener("change", () => startNewGame());
    }
  }
  $("candidate-filter").addEventListener("change", () => render());

  async function api(path, body) {
    $("error").hidden = true;
    const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Request failed");
    return data;
  }

  async function syncCatalogStrategies() {
    try {
      const cat = await api("/api/catalog");
      const strategies = [...(cat.strategies || []), "external"];
      for (const idx of [0, 1]) {
        const select = $(`p${idx}-strategy`);
        const current = select.value || (idx === 0 ? "minimax" : "mcts");
        select.replaceChildren();
        strategies.forEach(key => {
          const label = BUILTIN_LABELS[key] || `${key} (${cat.strategy_paths?.[key] || "custom"})`;
          select.add(new Option(label, key));
        });
        if ([...select.options].some(o => o.value === current)) select.value = current;
      }
    } catch (_) {}
  }

  function stopAuto() { if (autoTimer) { clearInterval(autoTimer); autoTimer = null; } }

  function setThinking(flag) {
    busy = flag;
    $("status").classList.toggle("thinking", flag);
    if (flag) $("status").textContent = "Bot thinking...";
  }

  async function startNewGame() {
    if (busy) return;
    setThinking(true);
    stopAuto();
    selectedFrom = null;
    syncCardVisibility();
    try {
      await syncCatalogStrategies();
      const g = $("cfg-game").value;
      const mode = $("cfg-mode").value;
      const humanSide = Number($("cfg-side").value);
      const bot0 = readBotSpec(0);
      const bot1 = readBotSpec(1);
      const activeBot = mode === "pve" ? (humanSide === 1 ? bot1 : bot0) : bot0;
      session = await api("/api/games", {
        game: g,
        mode,
        human_side: humanSide,
        bot: activeBot,
        bot2: bot1,
      });
      render();
    } catch (e) { $("error").hidden = false; $("error").textContent = e.message; }
    finally { setThinking(false); render(); }
  }

  async function sendHumanMove(move) {
    if (!isHumanTurn()) return;
    setThinking(true);
    try {
      session = await api(`/api/games/${session.id}/move`, { move });
      selectedFrom = null;
    } catch (e) { $("error").hidden = false; $("error").textContent = e.message; }
    finally { setThinking(false); render(); }
  }

  async function stepBot() {
    if (busy || !session || session.result !== null) { if (session?.result !== null) stopAuto(); return; }
    setThinking(true);
    try {
      session = await api(`/api/games/${session.id}/step`, {});
      if (session.result !== null) stopAuto();
    } catch (e) { stopAuto(); $("error").hidden = false; $("error").textContent = e.message; }
    finally { setThinking(false); render(); }
  }

  async function undoMove() {
    if (busy || !session || !session.moves.length) return;
    stopAuto();
    setThinking(true);
    try {
      session = await api(`/api/games/${session.id}/undo`, {});
      selectedFrom = null;
    } catch (e) { $("error").hidden = false; $("error").textContent = e.message; }
    finally { setThinking(false); render(); }
  }

  function playerSummary(p, gName) {
    if (!p) return "";
    if (p.type === "human") return "human player";
    if (p.type === "external") return `external HTTP (/api/games/${session?.id}/observe & /act)`;
    if (p.strategy.endsWith(":MCTSAgent")) {
      return `c=${Number(p.params?.c ?? 1.4).toFixed(2)} · iter=${p.budget?.iterations ?? 1000} · ${p.params?.rollout_policy || "random"} · ${p.params?.uct_variant || "standard"} · tree=${p.params?.tree_policy || "all"}`;
    }
    if (p.strategy.endsWith(":RandomAgent")) return "random baseline";
    if (p.strategy.endsWith(":MinimaxAgent")) {
      const modeLabel = p.params?.pvs
        ? `pvs+quiesce+${p.params?.eval_mode || "heuristic"} (C++)`
        : (p.params?.alpha_beta === false ? "minimax" : "alpha-beta");
      return `depth=${p.budget?.depth ?? (gName === "tic_tac_toe" ? 9 : 2)} · ${modeLabel}`;
    }
    return p.strategy;
  }

  function renderXiangqi(grid) {
    grid.className = "board-grid xiangqi-board";
    function line(left, top, width, height) {
      const el = cell("", "x-line");
      Object.assign(el.style, { left: `${left}%`, top: `${top}%`, width, height });
      grid.append(el);
    }
    for (let r = 0; r < 10; r++) line(10, 8 + r * 84 / 9, "80%", "1px");
    for (let c = 0; c < 9; c++) {
      line(10 + c * 10, 8, "1px", `${84 * 4 / 9}%`);
      line(10 + c * 10, 8 + 84 * 5 / 9, "1px", `${84 * 4 / 9}%`);
      if (c === 0 || c === 8) line(10 + c * 10, 8, "1px", "84%");
      const top = cell(c + 1, "x-coordinate");
      Object.assign(top.style, { left: `${10 + c * 10}%`, top: "2%" });
      const bottom = cell(String.fromCharCode(65 + c), "x-coordinate");
      Object.assign(bottom.style, { left: `${10 + c * 10}%`, bottom: "2%" });
      grid.append(top, bottom);
    }
    for (const row of [0, 7]) {
      const palace = cell("", "x-palace");
      Object.assign(palace.style, { position: "absolute", left: "40%", top: `${8 + row * 84 / 9}%`, width: "20%", height: `${168 / 9}%`, background: "linear-gradient(to top right, transparent calc(50% - .5px), #6b5331 50%, transparent calc(50% + .5px)), linear-gradient(to bottom right, transparent calc(50% - .5px), #6b5331 50%, transparent calc(50% + .5px))" });
      palace.setAttribute("aria-hidden", "true");
      grid.append(palace);
    }
    grid.append(cell("River", "x-river"));
    const mapRow = r => flipped ? (9 - r) : r;
    const mapCol = c => flipped ? (8 - c) : c;
    const last = session.last_move;
    if (last && last.length === 4) {
      const origin = cell("", "x-origin");
      Object.assign(origin.style, { left: `${10 + mapCol(last[1]) * 10}%`, top: `${8 + mapRow(last[0]) * 84 / 9}%` });
      grid.append(origin);
    }
    const targets = new Set(
      selectedFrom
        ? session.legal_moves.filter(m => m[0] === selectedFrom[0] && m[1] === selectedFrom[1]).map(m => `${m[2]},${m[3]}`)
        : []
    );
    session.board.forEach((code, idx) => {
      const r = Math.floor(idx / 9), c = idx % 9;
      if (code) {
        const [glyph] = XIANGQI_INFO[code];
        const isSel = selectedFrom && selectedFrom[0] === r && selectedFrom[1] === c;
        const isLast = last && last.length === 4 && last[2] === r && last[3] === c;
        const el = cell(glyph, `x-piece${code > 0 ? " red" : ""}${isSel ? " selected" : ""}${isLast ? " last-move" : ""}`);
        Object.assign(el.style, { left: `${10 + mapCol(c) * 10}%`, top: `${8 + mapRow(r) * 84 / 9}%`, cursor: "pointer" });
        el.addEventListener("click", () => {
          if (!isHumanTurn()) return;
          if (selectedFrom && targets.has(`${r},${c}`)) { sendHumanMove([selectedFrom[0], selectedFrom[1], r, c]); return; }
          if (code * session.to_move > 0) { selectedFrom = [r, c]; render(); }
        });
        grid.append(el);
      }
      if (targets.has(`${r},${c}`)) {
        const hint = cell("", "x-node target-hint");
        Object.assign(hint.style, { left: `${10 + mapCol(c) * 10}%`, top: `${8 + mapRow(r) * 84 / 9}%` });
        hint.addEventListener("click", () => sendHumanMove([selectedFrom[0], selectedFrom[1], r, c]));
        grid.append(hint);
      }
    });
  }

  function render() {
    if (!session) return;
    const gName = session.game.name;
    const grid = $("board");
    grid.replaceChildren();
    $("ranks").replaceChildren();
    $("files").replaceChildren();
    $("board-stage").classList.toggle("xiangqi", gName === "xiangqi");
    $("game-label").textContent = gName === "xiangqi" ? "9×10 Xiangqi" : (gName === "gomoku" ? "15×15 Gomoku" : "3×3 Tic-tac-toe");
    $("board-position").textContent = `Ply ${session.moves.length}`;
    const sName = p => gName === "xiangqi" ? (p === 1 ? "Red" : "Black") : (p === 1 ? "Black" : "White");
    if (!busy) {
      $("status").textContent = session.result === null ? `${sName(session.to_move)} to move` : (session.result === 0 ? "Draw" : `${sName(session.result)} wins`);
    }
    updateEvalBar();

    if (gName === "xiangqi") {
      renderXiangqi(grid);
    } else {
      const size = session.game.size;
      grid.className = "board-grid";
      $("board-stage").style.setProperty("--board-size", size);
      for (let i = 0; i < size; i++) {
        const rIdx = flipped ? (size - 1 - i) : i;
        const cIdx = flipped ? (size - 1 - i) : i;
        $("ranks").append(cell(rIdx + 1));
        $("files").append(cell(String.fromCharCode(65 + cIdx)));
      }
      for (let disp = 0; disp < size * size; disp++) {
        const dRow = Math.floor(disp / size), dCol = disp % size;
        const r = flipped ? (size - 1 - dRow) : dRow;
        const c = flipped ? (size - 1 - dCol) : dCol;
        const stone = session.board[r * size + c];
        const sq = document.createElement("div");
        sq.className = `board-cell interactive${(r + c) % 2 ? " dark" : ""}`;
        if (size === 15 && HOSHI_15.has(`${r},${c}`) && !stone) sq.append(cell("", "hoshi-dot"));
        if (stone) {
          sq.append(cell("", `board-stone ${stone === 1 ? "black" : "white"}`));
        }
        if (session.last_move && session.last_move[0] === r && session.last_move[1] === c) sq.classList.add("last-move");
        if ((session.winning_line || []).some(m => m[0] === r && m[1] === c)) sq.classList.add("winning-cell");
        sq.addEventListener("click", () => { if (!stone && isHumanTurn()) sendHumanMove([r, c]); });
        grid.append(sq);
      }
    }

    $("player-black").textContent = session.players[0].name;
    $("player-white").textContent = session.players[1].name;
    $("side-black").textContent = gName === "xiangqi" ? "RED" : "BLACK";
    $("side-white").textContent = gName === "xiangqi" ? "BLACK" : "WHITE";
    $("config-black").textContent = playerSummary(session.players[0], gName);
    $("config-white").textContent = playerSummary(session.players[1], gName);

    const filterSide = $("candidate-filter").value;
    const lastTurn = [...session.moves].reverse().find(m =>
      m.metrics && m.metrics.candidates && (filterSide === "latest" || m.player === Number(filterSide))
    );
    const isMcts = lastTurn?.metrics.iterations !== undefined;
    const turnSideLabel = lastTurn ? `${sName(lastTurn.player)} (${lastTurn.player === 1 ? session.players[0].name : session.players[1].name})` : "";
    $("search-detail").textContent = !lastTurn
      ? "Make a move or step the bot to inspect root candidates."
      : isMcts
      ? `${turnSideLabel} · ${lastTurn.metrics.iterations} iterations · c=${Number(lastTurn.metrics.c ?? 1.4).toFixed(2)} · ${lastTurn.metrics.rollout || "random"} rollout · ${lastTurn.metrics.uct_variant || "standard"}`
      : `${turnSideLabel} · Depth ${lastTurn.metrics.depth ?? "—"} · ${lastTurn.metrics.nodes ?? 0} nodes · ${lastTurn.metrics.cutoffs ?? 0} cutoffs`;
    $("candidate-value-label").textContent = isMcts ? "Wins (W)" : "Score";
    $("candidates").replaceChildren();
    const cands = [...(lastTurn?.metrics.candidates || [])].sort((a, b) => isMcts ? b.visits - a.visits : b.score - a.score).slice(0, 6);
    const maxWeight = cands.length
      ? Math.max(1, ...cands.map(c => isMcts ? (c.visits || 1) : Math.abs(c.score || 1)))
      : 1;
    cands.forEach(c => {
      const chosen = sameMove(c.move, lastTurn.move);
      const row = document.createElement("div");
      row.className = `candidate-row${chosen ? " chosen" : ""}`;
      const share = isMcts ? Math.round(((c.visits || 0) / maxWeight) * 100) : 0;
      row.style.setProperty("--visit-share", `${share}%`);
      row.append(cell(coordinate(c.move)), cell(isMcts ? c.wins : c.score), cell(isMcts ? c.visits : "—"), cell(isMcts ? `${(c.score * 100).toFixed(1)}%` : "—"));
      $("candidates").append(row);
    });
    if (!cands.length) $("candidates").append(cell("No AI search metrics yet.", "empty-state"));

    $("move-count").textContent = `${session.moves.length} plies`;
    $("history").replaceChildren();
    session.moves.forEach((m, i) => {
      const row = document.createElement("div");
      row.className = "history-row";
      row.append(cell(i + 1), cell(`${sName(m.player)} ${coordinate(m.move)}`), cell(`${(m.think_ms / 1000).toFixed(2)}s`));
      $("history").append(row);
    });
  }

  $("new-game").addEventListener("click", startNewGame);
  $("btn-step").addEventListener("click", stepBot);
  $("btn-auto").addEventListener("click", () => { stopAuto(); autoTimer = setInterval(stepBot, 350); });
  $("btn-pause").addEventListener("click", stopAuto);
  $("btn-undo").addEventListener("click", undoMove);
  $("btn-export").addEventListener("click", () => { if (session) window.location.href = `/api/games/${session.id}/export`; });
  $("flip-board").addEventListener("click", () => { flipped = !flipped; render(); });
  updatePlayerBudget(0);
  updatePlayerBudget(1);
  syncCardVisibility();
  startNewGame();
})();
</script>
</body>
</html>
"""


class LiveArenaServer(ThreadingHTTPServer):
    def __init__(self, server_address, RequestHandlerClass):
        super().__init__(server_address, RequestHandlerClass)
        self.sessions: dict[str, LiveSession] = {}
        self.sessions_lock = threading.Lock()
        self.latest_session_id: str | None = None


class LiveArenaHandler(BaseHTTPRequestHandler):
    server: LiveArenaServer

    def log_message(self, format, *args):
        pass

    def _send_json(self, status: int, data: dict):
        safe_data = _sanitize_json_value(data)
        body = json.dumps(safe_data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def _send_html(self, status: int, html: str, filename: str | None = None):
        body = html.encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def _resolve_session(self, session_id: str | None) -> LiveSession | None:
        sid = session_id or self.server.latest_session_id
        if not sid:
            return None
        return self.server.sessions.get(sid)

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            query = parse_qs(parsed.query)

            if path == "/":
                css = files("src.reporting").joinpath("assets/styles.css").read_text(encoding="utf-8")
                page = LIVE_HTML.replace("/* REPORT_CSS */", css)
                self._send_html(HTTPStatus.OK, page)
                return

            if path in ("/api/catalog", "/api/v1/catalog"):
                strategies = discover_strategies()
                self._send_json(HTTPStatus.OK, {
                    "games": ["tic_tac_toe", "gomoku", "xiangqi"],
                    "modes": ["pve", "pvp", "eve"],
                    "strategies": list(strategies.keys()),
                    "strategy_paths": strategies,
                    "uct_variants": list(UCT_VARIANTS),
                    "rollout_policies": list(ROLLOUT_POLICIES),
                })
                return

            if path in ("/observe", "/api/observe"):
                q_id = query.get("game_id", query.get("id", [None]))[0]
                session = self._resolve_session(q_id)
                if not session:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game session not found"})
                    return
                with session.lock:
                    self._send_json(HTTPStatus.OK, session.observation())
                return

            parts = [p for p in path.split("/") if p]
            if len(parts) >= 3 and parts[0] == "api" and parts[-2] == "games":
                session_id = parts[-1]
                session = self.server.sessions.get(session_id)
                if not session:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game session not found"})
                    return
                with session.lock:
                    self._send_json(HTTPStatus.OK, session.snapshot())
                return

            if len(parts) >= 4 and parts[0] == "api" and (
                (parts[-3] == "games" and parts[-1] == "observe")
                or (parts[-2] == "agent" and parts[-1] == "observation")
            ):
                session_id = parts[-2] if parts[-1] == "observe" else parts[-3]
                session = self.server.sessions.get(session_id)
                if not session:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game session not found"})
                    return
                with session.lock:
                    self._send_json(HTTPStatus.OK, session.observation())
                return

            if len(parts) >= 4 and parts[0] == "api" and parts[-3] == "games" and parts[-1] == "export":
                session_id = parts[-2]
                session = self.server.sessions.get(session_id)
                if not session:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game session not found"})
                    return
                with session.lock:
                    record = session.to_match_record()
                metadata = {
                    "schema_version": 1,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "strategies": [p["strategy"] for p in record["players"]],
                }
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_dir = Path(tmp)
                    export_report(tmp_dir, [record], metadata)
                    html = (tmp_dir / "report.html").read_text(encoding="utf-8")
                self._send_html(HTTPStatus.OK, html, filename=f"replay-{session_id}.html")
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
        except Exception as error:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"})

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")
            query = parse_qs(parsed.query)
            try:
                payload = self._read_json()
            except Exception as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {error}"})
                return

            if path in ("/api/games", "/api/v1/games"):
                try:
                    session = LiveSession(payload)
                except (ValueError, TypeError, KeyError) as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                with self.server.sessions_lock:
                    self.server.sessions[session.id] = session
                    self.server.latest_session_id = session.id
                self._send_json(HTTPStatus.CREATED, session.snapshot())
                return

            if path in ("/act", "/api/act"):
                q_id = payload.get("game_id") or payload.get("id") or query.get("game_id", [None])[0]
                session = self._resolve_session(q_id)
                if not session:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game session not found"})
                    return
                with session.lock:
                    try:
                        session.apply_external_action(
                            payload.get("move"),
                            metrics=payload.get("metrics"),
                            think_ms=payload.get("think_ms", 0.0),
                            turn_id=payload.get("turn_id"),
                            auto_reply=payload.get("auto_reply", True),
                        )
                    except RuntimeError as error:
                        self._send_json(HTTPStatus.CONFLICT, {"error": str(error)})
                        return
                    except (ValueError, TypeError) as error:
                        self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(error)})
                        return
                    self._send_json(HTTPStatus.OK, session.snapshot())
                return

            parts = [p for p in path.split("/") if p]
            if len(parts) >= 4 and parts[0] == "api" and (
                parts[-3] == "games" or (len(parts) >= 5 and parts[-4] == "games" and parts[-2] == "agent")
            ):
                if parts[-2] == "agent" and parts[-1] == "decision":
                    session_id = parts[-3]
                    action = "act"
                else:
                    session_id = parts[-2]
                    action = parts[-1]
                session = self.server.sessions.get(session_id)
                if not session:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game session not found"})
                    return

                with session.lock:
                    try:
                        if action in ("move", "moves"):
                            auto_reply = payload.get("auto_reply", True)
                            session.apply_human_move(payload.get("move"), auto_reply=auto_reply)
                        elif action in ("act", "decision"):
                            session.apply_external_action(
                                payload.get("move"),
                                metrics=payload.get("metrics"),
                                think_ms=payload.get("think_ms", 0.0),
                                turn_id=payload.get("turn_id"),
                                auto_reply=payload.get("auto_reply", True),
                            )
                        elif action in ("step", "control"):
                            session.step_bot()
                        elif action == "undo":
                            session.undo_move()
                        else:
                            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown action: {action}"})
                            return
                    except RuntimeError as error:
                        self._send_json(HTTPStatus.CONFLICT, {"error": str(error)})
                        return
                    except (ValueError, TypeError) as error:
                        self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(error)})
                        return
                    self._send_json(HTTPStatus.OK, session.snapshot())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
        except Exception as error:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"})


def create_server(host="127.0.0.1", port=8000) -> LiveArenaServer:
    return LiveArenaServer((host, port), LiveArenaHandler)


def run_server(host="127.0.0.1", port=8000):
    server = create_server(host, port)
    actual_host, actual_port = server.server_address
    print(f"Live Demo Arena running at http://{actual_host}:{actual_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
