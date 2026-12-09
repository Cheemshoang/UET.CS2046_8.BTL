import json
import hashlib
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.web.server import create_server


class WebServerTests(unittest.TestCase):
    def test_mcts_tree_policy_reaches_each_bot_on_all_games(self):
        for game in ("tic_tac_toe", "gomoku", "xiangqi"):
            with self.subTest(game=game):
                status, session = self._request("/api/games", {
                    "game": game, "mode": "eve",
                    "bot": {"strategy": "mcts", "tree_policy": "heuristic",
                            "budget": {"iterations": 2}, "max_rollout_steps": 1},
                    "bot2": {"strategy": "mcts", "tree_policy": "all",
                             "budget": {"iterations": 2}, "max_rollout_steps": 1},
                })
                self.assertEqual(status, 201)
                for idx, policy in enumerate(("heuristic", "all")):
                    self.assertEqual(session["players"][idx]["params"]["tree_policy"], policy)
                    status, after = self._request(f"/api/games/{session['id']}/step", {})
                    self.assertEqual(status, 200)
                    metrics = after["moves"][-1]["metrics"]
                    self.assertEqual(metrics["tree_policy"], policy)
                    if policy == "all":
                        self.assertEqual(metrics["root_candidate_count"], metrics["root_legal_count"])
                    else:
                        self.assertLessEqual(metrics["root_candidate_count"], metrics["root_legal_count"])

    def test_invalid_tree_policy_is_rejected_before_starting_a_game(self):
        with self.assertRaises(HTTPError) as caught:
            self._request("/api/games", {
                "game": "tic_tac_toe", "mode": "eve",
                "bot": {"strategy": "mcts", "tree_policy": "invalid"},
            })
        self.assertEqual(caught.exception.code, 400)
        self.assertIn("tree_policy", caught.exception.read().decode("utf-8"))

    def test_removed_uct_choices_are_rejected_before_starting_a_game(self):
        for variant in ("ucb1_tuned", "progressive_bias", "puct"):
            with self.subTest(variant=variant), self.assertRaises(HTTPError) as caught:
                self._request("/api/games", {
                    "game": "tic_tac_toe", "mode": "eve",
                    "bot": {"strategy": "mcts", "uct_variant": variant},
                })
            self.assertEqual(caught.exception.code, 400)
            self.assertIn("uct_variant", caught.exception.read().decode("utf-8"))

    def setUp(self):
        self.server = create_server("127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(self.base_url + path, data=data, headers=headers)
        with urlopen(req, timeout=10) as resp:
            content_type = resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8")
            if "application/json" in content_type:
                return resp.status, json.loads(raw)
            return resp.status, raw

    def test_pve_and_eve_for_all_three_games_and_offline_export(self):
        status, catalog = self._request("/api/catalog")
        self.assertEqual(status, 200)
        self.assertEqual(set(catalog["games"]), {"tic_tac_toe", "gomoku", "xiangqi"})
        self.assertEqual(catalog["uct_variants"], ["standard", "no_sqrt", "no_log"])

        test_cases = [
            ("tic_tac_toe", [1, 1], [9, 9], {"strategy": "minimax", "depth": 4}),
            ("gomoku", [7, 7], [7, 7], {"strategy": "minimax", "depth": 1}),
            ("xiangqi", [9, 0, 8, 0], [9, 0, 0, 0], {"strategy": "mcts", "iterations": 15, "rollout_policy": "heuristic"}),
        ]

        for game_name, valid_move, invalid_move, bot_cfg in test_cases:
            with self.subTest(game=game_name):
                status, game_state = self._request("/api/games", {
                    "game": game_name,
                    "mode": "pve",
                    "human_side": 1,
                    "bot": bot_cfg,
                })
                self.assertEqual(status, 201)
                gid = game_state["id"]

                # Valid human move -> triggers automatic bot reply in PvE
                status, after_move = self._request(f"/api/games/{gid}/move", {"move": valid_move})
                self.assertEqual(status, 200)
                self.assertEqual(len(after_move["moves"]), 2)
                self.assertEqual(after_move["moves"][0]["move"], valid_move)
                self.assertTrue(after_move["moves"][1]["metrics"].get("candidates"))

                # Undo rewinds the human+bot move pair in PvE back to ply 0, then replay move
                status, undone = self._request(f"/api/games/{gid}/undo", {})
                self.assertEqual(status, 200)
                self.assertEqual(len(undone["moves"]), 0)
                status, after_move = self._request(f"/api/games/{gid}/move", {"move": valid_move})
                self.assertEqual(status, 200)
                self.assertEqual(len(after_move["moves"]), 2)

                # Invalid move is rejected with HTTP 422
                with self.assertRaises(HTTPError) as ctx:
                    self._request(f"/api/games/{gid}/move", {"move": invalid_move})
                self.assertEqual(ctx.exception.code, 422)

                # Export offline replay HTML
                status, html = self._request(f"/api/games/{gid}/export")
                self.assertEqual(status, 200)
                self.assertIn('<script id="report-data" type="application/json">', html)
                self.assertNotIn("fetch(", html)

        # EvE stepping test
        status, eve_state = self._request("/api/games", {
            "game": "tic_tac_toe",
            "mode": "eve",
            "bot": {"strategy": "random"},
        })
        self.assertEqual(status, 201)
        # Clicking a human move in EvE mode is rejected with HTTP 422
        with self.assertRaises(HTTPError) as ctx:
            self._request(f"/api/games/{eve_state['id']}/move", {"move": [0, 0]})
        self.assertEqual(ctx.exception.code, 422)

        status, stepped = self._request(f"/api/games/{eve_state['id']}/step", {})
        self.assertEqual(status, 200)
        self.assertEqual(len(stepped["moves"]), 1)
        self.assertIsNone(stepped["result"])
        self.assertEqual(stepped["reason"], "in_progress")

        # Exporting an unfinished match preserves result=null and reason="in_progress" (not draw=0)
        status, eve_html = self._request(f"/api/games/{eve_state['id']}/export")
        self.assertEqual(status, 200)
        self.assertIn('"result": null', eve_html)
        self.assertIn('"reason": "in_progress"', eve_html)

    def test_protocols_strategy_autodiscovery_and_external_observe_act_api(self):
        from src.contracts import GameProtocol, StrategyProtocol
        from src.games.connect_n import ConnectN
        from src.games.xiangqi import Xiangqi
        from src.strategies.mcts import MCTSAgent
        from src.strategies.minimax import MinimaxAgent
        from src.strategies.random_agent import RandomAgent
        from src.web.server import discover_strategies

        # 1. Runtime checkable Protocols for Game and Strategy
        for game_inst in (ConnectN(), Xiangqi()):
            self.assertIsInstance(game_inst, GameProtocol)
            for bot_cls in (MinimaxAgent, MCTSAgent, RandomAgent):
                self.assertIsInstance(bot_cls(game_inst), StrategyProtocol)

        # 2. Auto-discovery of strategies in src/strategies/*.py
        discovered = discover_strategies()
        self.assertTrue({"minimax", "mcts", "random"}.issubset(discovered.keys()))
        status, catalog = self._request("/api/catalog")
        self.assertEqual(status, 200)
        self.assertIn("strategy_paths", catalog)
        self.assertTrue({"minimax", "mcts", "random"}.issubset(catalog["strategy_paths"].keys()))

        # 3. External C++/Rust/LLM HTTP REST API (/observe and /act)
        status, ext_game = self._request("/api/games", {
            "game": "tic_tac_toe",
            "mode": "eve",
            "bot": {"type": "external", "name": "Rust AlphaBeta"},
            "bot2": {"strategy": "minimax", "depth": 4},
        })
        self.assertEqual(status, 201)
        gid = ext_game["id"]

        # GET /api/games/{id}/observe and top-level /observe
        status, obs = self._request(f"/api/games/{gid}/observe")
        self.assertEqual(status, 200)
        self.assertEqual(obs["turn_id"], 0)
        self.assertEqual(obs["to_move"], 1)
        self.assertEqual(len(obs["legal_moves"]), 9)
        status, obs_top = self._request("/observe")
        self.assertEqual(status, 200)
        self.assertEqual(obs_top["id"], gid)

        # POST /api/games/{id}/act with custom metrics and turn_id
        status, acted = self._request(f"/api/games/{gid}/act", {
            "turn_id": 0,
            "move": [1, 1],
            "think_ms": 1.25,
            "metrics": {"nodes": 1024, "depth": 9, "candidates": [{"move": [1, 1], "score": 0}]},
        })
        self.assertEqual(status, 200)
        self.assertEqual(acted["turn_id"], 1)
        self.assertEqual(acted["moves"][0]["move"], [1, 1])
        self.assertEqual(acted["moves"][0]["metrics"]["nodes"], 1024)

        # Duplicate / stale turn_id is rejected with HTTP 409 Conflict
        with self.assertRaises(HTTPError) as ctx:
            self._request(f"/api/games/{gid}/act", {"turn_id": 0, "move": [0, 0]})
        self.assertEqual(ctx.exception.code, 409)

    def test_pure_nnue_preset_uses_shipped_checkpoint_on_each_game(self):
        weights = Path(__file__).resolve().parents[1] / "src/neural/weights/pure_rl"
        manifest = json.loads((weights / "manifest.json").read_text())
        hashes = {w["dest"]: w["sha256"] for w in manifest["weights"]}
        status, catalog = self._request("/api/catalog")
        self.assertIn("pvs_nnue", catalog["strategies"])
        for game in ("tic_tac_toe", "gomoku", "xiangqi"):
            with self.subTest(game=game):
                status, session = self._request("/api/games", {
                    "game": game, "mode": "eve",
                    "bot": {"strategy": "pvs_nnue"},
                    "bot2": {"strategy": "random"},
                })
                self.assertEqual(status, 201)
                player = session["players"][0]
                params = player["params"]
                short = "ttt" if game == "tic_tac_toe" else game
                expected = weights / f"nnue_{short}.nnue"
                self.assertEqual(Path(params["nnue_weights"]), expected)
                self.assertEqual(hashlib.sha256(expected.read_bytes()).hexdigest(), hashes[expected.name])
                self.assertEqual(params["eval_mode"], "pure_nnue")
                self.assertTrue(params["pvs"] and params["quiescence"] and params["use_cpp"])
                self.assertEqual(player["budget"]["depth"], 9 if game == "tic_tac_toe" else 4)
                if game == "xiangqi":
                    self.assertEqual(params["max_candidates"], 16)
                status, after = self._request(f"/api/games/{session['id']}/step", {})
                self.assertEqual(status, 200)
                self.assertEqual(len(after["moves"]), 1)
                metrics = after["moves"][0]["metrics"]
                self.assertEqual(metrics["backend"], "cpp17")
                self.assertEqual(metrics["eval_mode"], "pure_nnue")
