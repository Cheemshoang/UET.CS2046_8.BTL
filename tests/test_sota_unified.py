import random
import tempfile
import unittest
from pathlib import Path

from src.contracts import State
from src.games.connect_n import ConnectN
from src.games.xiangqi import ADVISOR, CANNON, GENERAL, HORSE, INITIAL_BOARD, ROOK, SOLDIER, Xiangqi
from src.neural.cpp_bridge import cpp_compute_zobrist, cpp_eval_nnue_state, get_cpp_lib
from src.neural.nnue import NNUEEvaluator, clear_nnue_cache
try:
    from src.neural.nnue_torch import TorchNNUE
except ImportError:
    TorchNNUE = None
from src.simulation.match import play_match
from src.strategies.mcts import MCTSAgent
from src.strategies.minimax import MinimaxAgent


class UnifiedSotaTests(unittest.TestCase):
    @unittest.skipIf(TorchNNUE is None, "PyTorch training extra is not installed")
    def test_nnue_python_pytorch_and_cpp_exact_parity(self):
        lib = get_cpp_lib()
        self.assertIsNotNone(lib, "cpp_engine.dll should be compiled and loadable")
        with tempfile.TemporaryDirectory() as tmp:
            for game in (ConnectN("tic_tac_toe", 3, 3), ConnectN("gomoku", 15, 5), Xiangqi()):
                state = game.initial_state()
                if game.name == "gomoku":
                    for mv in ((7, 7), (7, 8), (8, 7), (6, 8)):
                        state = game.apply_move(state, mv)
                elif game.name == "xiangqi":
                    for mv in ((9, 1, 7, 2), (2, 1, 2, 4)):
                        state = game.apply_move(state, mv)

                ev = NNUEEvaluator.create_initialized(game.name, seed=123)
                path = Path(tmp) / f"{game.name}.nnue"
                ev.save(path)

                reloaded = NNUEEvaluator.load(game.name, path)
                v_py = reloaded.evaluate(state)
                v_cpp = cpp_eval_nnue_state(game.name, state, path)
                self.assertIsNotNone(v_cpp)
                self.assertAlmostEqual(v_py, v_cpp, places=5)

                # Torch round-trip export preserves value and survives rapid consecutive overwrites on Windows
                t_model = TorchNNUE.from_evaluator(reloaded)
                path2 = Path(tmp) / f"{game.name}_rt.nnue"
                for _ in range(10):
                    t_model.export(path2)
                self.assertAlmostEqual(v_py, NNUEEvaluator.load(game.name, path2).evaluate(state), places=5)

                # Same-path overwrite must invalidate C++17 DLL static cache immediately on Windows
                ev_new = NNUEEvaluator.create_initialized(game.name, seed=999)
                ev_new.save(path)
                clear_nnue_cache()
                v_new_py = ev_new.evaluate(state)
                v_new_cpp = cpp_eval_nnue_state(game.name, state, path)
                self.assertIsNotNone(v_new_cpp)
                self.assertAlmostEqual(v_new_py, v_new_cpp, places=5)
                self.assertGreater(abs(v_new_cpp - v_cpp), 1e-4)

    def test_quiescence_avoids_horizon_rook_sacrifice_on_xiangqi(self):
        game = Xiangqi()
        # Red Rook at (5, 4) can capture Black Soldier at (2, 4), which is defended by Black Rook at (2, 0).
        # At depth=1 without quiescence, greedy leaf eval thinks capturing Soldier (+100+) is good;
        # with quiescence=True, it sees Black Rook recapturing Red Rook (-900) and avoids the blunder!
        board = [0] * 90
        board[9 * 9 + 4] = GENERAL
        board[0 * 9 + 3] = -GENERAL
        board[5 * 9 + 4] = ROOK
        board[2 * 9 + 4] = -SOLDIER
        board[2 * 9 + 0] = -ROOK
        board[7 * 9 + 1] = CANNON
        state = State(tuple(board), to_move=1)

        for use_cpp in (False, True):
            pvs_bot = MinimaxAgent(
                game,
                max_candidates=16,
                alpha_beta=True,
                pvs=True,
                quiescence=True,
                eval_mode="heuristic",
                use_cpp=use_cpp,
            )
            dec = pvs_bot.select_move(state, game.legal_moves(state), {"depth": 1, "timeout_seconds": 10}, random.Random(42))
            self.assertNotEqual(dec.move, (5, 4, 2, 4), f"Failed horizon check (use_cpp={use_cpp})")






    def test_xiangqi_nnue_scale_preserves_material_and_cpp_python_parity(self):
        xq = Xiangqi()
        # 1. Exact Python vs C++17 leaf_eval parity at depth=1 (quiescence=False) using real NNUE weights
        st = xq.initial_state()
        for mv in ((7, 1, 7, 4), (0, 1, 2, 2)):
            st = xq.apply_move(st, mv)
        legal = xq.legal_moves(st)
        py_bot = MinimaxAgent(
            xq, max_candidates=12, alpha_beta=True, pvs=True, quiescence=False, eval_mode="nnue", use_cpp=False
        )
        cpp_bot = MinimaxAgent(
            xq, max_candidates=12, alpha_beta=True, pvs=True, quiescence=False, eval_mode="nnue", use_cpp=True
        )
        cpp_dec = cpp_bot.select_move(st, legal, {"depth": 1, "timeout_seconds": 10}, random.Random(42))
        self.assertEqual(cpp_dec.metrics["backend"], "cpp17")
        for cand in cpp_dec.metrics["candidates"]:
            child = xq.apply_move(st, tuple(cand["move"]))
            expected_py_score = -py_bot._leaf_value(child)
            self.assertLessEqual(
                abs(int(cand["score"]) - expected_py_score),
                1,
                f"C++/Python NNUE leaf score mismatch on {cand['move']}: cpp={cand['score']} vs py={expected_py_score}",
            )

        # 2. Tactical material discipline: with n_scale=75 (< 100cp Soldier < 200cp Advisor),
        # even an extreme NNUE weight file never overrides capturing a free enemy Horse (+400) or Advisor (+200).
        board = [0] * 90
        board[9 * 9 + 4] = GENERAL
        board[0 * 9 + 3] = -GENERAL
        board[5 * 9 + 4] = ROOK
        board[2 * 9 + 4] = -HORSE   # Free undefended enemy Horse on same file (+400cp)
        board[8 * 9 + 3] = ADVISOR
        tact_state = State(tuple(board), to_move=1)
        tact_legal = xq.legal_moves(tact_state)
        for use_cpp in (False, True):
            bot = MinimaxAgent(
                xq, max_candidates=16, alpha_beta=True, pvs=True, quiescence=True, eval_mode="nnue", use_cpp=use_cpp
            )
            dec = bot.select_move(tact_state, tact_legal, {"depth": 2, "timeout_seconds": 10}, random.Random(7))
            self.assertEqual(dec.move, (5, 4, 2, 4), f"Failed to capture free Horse (use_cpp={use_cpp})")



    def test_external_elo_protocols_and_mle_ci(self):
        from scripts.evaluate_external_elo import (
            fit_anchored_mle_elo_with_ci,
            gomocup_format_board_commands,
            gomocup_parse_move_line,
            xiangqi_state_to_fen,
            xiangqi_step_to_uci,
            xiangqi_uci_to_step,
        )

        # 1. Xiangqi FEN generation on initial state and after Central Cannon (7, 1) -> (7, 4)
        xq = Xiangqi()
        st0 = xq.initial_state()
        self.assertEqual(
            xiangqi_state_to_fen(st0),
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
        )
        st1 = xq.apply_move(st0, (7, 1, 7, 4))
        fen1 = xiangqi_state_to_fen(st1)
        self.assertTrue(
            fen1.startswith("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/4C2C1/9/RNBAKABNR b "),
            f"Unexpected Xiangqi FEN after Central Cannon: {fen1}",
        )

        # 2. Xiangqi UCI coordinate round-trip (rank_base=1 with 2-digit rank 10 & rank_base=0 Cyclone)
        self.assertEqual(xiangqi_step_to_uci((0, 1, 2, 2), rank_base=1), "b10c8")
        self.assertEqual(xiangqi_uci_to_step("b10c8", rank_base=1), (0, 1, 2, 2))
        self.assertEqual(xiangqi_step_to_uci((0, 0, 0, 1), rank_base=1), "a10b10")
        self.assertEqual(xiangqi_uci_to_step("a10b10", rank_base=1), (0, 0, 0, 1))
        self.assertEqual(xiangqi_step_to_uci((7, 1, 7, 4), rank_base=1), "b3e3")
        self.assertEqual(xiangqi_uci_to_step("b3e3", rank_base=1), (7, 1, 7, 4))
        self.assertEqual(xiangqi_step_to_uci((0, 1, 2, 2), rank_base=0), "b9c7")
        self.assertEqual(xiangqi_uci_to_step("b9c7", rank_base=0), (0, 1, 2, 2))
        self.assertEqual(xiangqi_step_to_uci((9, 4, 8, 4), rank_base=0), "e0e1")
        self.assertEqual(xiangqi_uci_to_step("e0e1", rank_base=0), (9, 4, 8, 4))

        # 3. Gomocup BOARD formatting (1 = to_move, 2 = opponent) and noisy stdout parsing
        gm = ConnectN("gomoku", 15, 5)
        g_st = gm.initial_state()
        g_st = gm.apply_move(g_st, (7, 7))  # P1 at (r=7, c=7)
        g_st = gm.apply_move(g_st, (6, 8))  # P2 at (r=6, c=8), now to_move == 1
        cmds_p1 = gomocup_format_board_commands(g_st, size=15)
        self.assertEqual(cmds_p1[0], "BOARD")
        self.assertEqual(cmds_p1[-1], "DONE")
        self.assertIn("7,7,1", cmds_p1)
        self.assertIn("8,6,2", cmds_p1)

        g_st_p2 = gm.apply_move(g_st, (7, 8))  # P1 plays (r=7, c=8), now to_move == -1
        cmds_p2 = gomocup_format_board_commands(g_st_p2, size=15)
        self.assertIn("8,6,1", cmds_p2)  # P2's own stone becomes field 1
        self.assertIn("7,7,2", cmds_p2)  # P1's stones become field 2
        self.assertIn("8,7,2", cmds_p2)
        self.assertEqual([int(ln.split(",")[2]) for ln in cmds_p2[1:-1]], [2, 1, 2])

        # Verify strict alternating order [2, 1, 2, 1, 2] even when opponent stones are contiguous in row-major order
        g_alt = gm.initial_state()
        for mv in ((6, 6), (7, 7), (6, 7), (7, 8), (6, 8)):
            g_alt = gm.apply_move(g_alt, mv)  # to_move == -1, P1 has row 6 open-3 above P2's row 7 stones
        cmds_alt = gomocup_format_board_commands(g_alt, size=15)
        self.assertEqual([int(ln.split(",")[2]) for ln in cmds_alt[1:-1]], [2, 1, 2, 1, 2])

        self.assertIsNone(gomocup_parse_move_line("MESSAGE depth 12 score +40"))
        self.assertIsNone(gomocup_parse_move_line("DEBUG eval=120"))
        self.assertIsNone(gomocup_parse_move_line("UNKNOWN command"))
        self.assertIsNone(gomocup_parse_move_line("   "))
        self.assertEqual(gomocup_parse_move_line(" 8, 7 "), (7, 8))

        # 4. Anchored 1D MLE Elo + Fisher 95% CI accuracy, monotonicity, and sample-size shrinkage
        elo_mid, ci_small = fit_anchored_mle_elo_with_ci([(3.0, 6, 1400.0), (3.0, 6, 1600.0)])
        self.assertLess(abs(elo_mid - 1500.0), 1.0)
        elo_hi, _ = fit_anchored_mle_elo_with_ci([(5.0, 6, 1400.0), (4.5, 6, 1600.0)])
        elo_lo, _ = fit_anchored_mle_elo_with_ci([(1.5, 6, 1400.0), (1.0, 6, 1600.0)])
        self.assertGreater(elo_hi, elo_mid)
        self.assertLess(elo_lo, elo_mid)
        elo_mid_4x, ci_large = fit_anchored_mle_elo_with_ci([(12.0, 24, 1400.0), (12.0, 24, 1600.0)])
        self.assertLess(abs(elo_mid_4x - 1500.0), 1.0)
        self.assertLess(ci_large, ci_small * 0.65)

    def test_gomoku_cpp_pvs_quiescence_catches_four_three_horizon_mate(self):
        gm = ConnectN("gomoku", 15, 5)
        bot = MinimaxAgent(
            gm,
            max_candidates=12,
            alpha_beta=True,
            pvs=True,
            quiescence=True,
            eval_mode="heuristic",
            use_cpp=True,
        )

        # 1. Exact 4-3 fork at depth=1: P1 plays (7, 7) creating BOTH a blocked Dead-Four
        #    (7,5)-(7,6)-(7,7)-(7,8) [O at (7,4), forcing O to block (7,9)] AND a vertical
        #    Live-Three (6,7)-(7,7)-(8,7) [open at (5,7) and (9,7)]. After forced block (7,9),
        #    quiesce Case-4 detects P1's unstoppable Live-Four -> score > +500,000,000!
        b = [0] * 225
        b[7 * 15 + 4] = -1
        for r, c in ((7, 5), (7, 6), (7, 8), (6, 7), (8, 7)):
            b[r * 15 + c] = 1
        for r, c in ((2, 2), (2, 3), (3, 2), (3, 3)):
            b[r * 15 + c] = -1
        st_43 = State(tuple(b), to_move=1)
        dec_43 = bot.select_move(st_43, gm.legal_moves(st_43), {"depth": 1, "timeout_seconds": 10}, random.Random(42))
        self.assertEqual(dec_43.metrics["backend"], "cpp17")
        self.assertEqual(dec_43.move, (7, 7), f"Failed to spot depth-1 4-3 fork win: {dec_43.metrics['candidates'][:5]}")
        top_43 = max(int(c["score"]) for c in dec_43.metrics["candidates"] if tuple(c["move"]) == (7, 7))
        self.assertGreater(top_43, 500_000_000, f"4-3 fork not scored as forced win in quiesce: {top_43}")

        # 2. Exact Gapped Live-Three defense at depth=1 (from the PELA 2023 row-9 threat _X_XX_):
        #    P1 has (9,3), _, (9,5), (9,6) open at (9,2), (9,4), (9,7). At depth=1, quiesce Case-4
        #    scores every non-blocking P2 move < -500,000,000 and forces P2 to block row 9!
        b2 = [0] * 225
        for r, c in ((9, 3), (9, 5), (9, 6)):
            b2[r * 15 + c] = 1
        for r, c in ((7, 7), (7, 8), (8, 7)):
            b2[r * 15 + c] = -1
        st_g3 = State(tuple(b2), to_move=-1)
        dec_g3 = bot.select_move(st_g3, gm.legal_moves(st_g3), {"depth": 1, "timeout_seconds": 10}, random.Random(42))
        self.assertIn(
            dec_g3.move,
            {(9, 2), (9, 4), (9, 7)},
            f"C++17 PVS quiesce failed to block Gapped Live-Three _X_XX_ at depth=1: {dec_g3.move}",
        )

    def test_cpp_incremental_accumulator_and_pure_nnue_zero_heuristic(self):
        from array import array
        from src.neural.cpp_bridge import cpp_eval_nnue_raw_state, cpp_search_move

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Exact incremental accumulator parity vs from-scratch cpp_eval_nnue_raw across TTT, Gomoku, Xiangqi
            for game, moves in (
                (ConnectN("tic_tac_toe", 3, 3), ((1, 1), (0, 0), (2, 2))),
                (ConnectN("gomoku", 15, 5), ((7, 7), (7, 8), (8, 7), (6, 8), (8, 8))),
                # Xiangqi sequence including piece moves, capture, and General movement inside palace!
                (Xiangqi(), ((7, 1, 7, 4), (0, 1, 2, 2), (9, 4, 8, 4), (0, 4, 1, 4), (7, 4, 3, 4))),
            ):
                st = game.initial_state()
                for mv in moves:
                    st = game.apply_move(st, mv)
                ev = NNUEEvaluator.create_initialized(game.name, seed=321)
                w_path = Path(tmp) / f"inc_{game.name}.nnue"
                ev.save(w_path)
                clear_nnue_cache()

                pure_scale = 400.0 if game.name == "xiangqi" else (3500.0 if game.name == "gomoku" else 300.0)
                dec = cpp_search_move(
                    game=game,
                    state=st,
                    legal_moves=game.legal_moves(st),
                    max_depth=1,
                    timeout_seconds=10.0,
                    max_candidates=12,
                    radius=2,
                    alpha_beta=False,
                    pvs=False,
                    quiescence=False,
                    iterative_deepening=False,
                    eval_mode="pure_nnue",
                    nnue_weights=str(w_path),
                    rng=random.Random(7),
                )
                self.assertIsNotNone(dec)
                for cand in dec.metrics["candidates"]:
                    child = game.apply_move(st, tuple(cand["move"]))
                    if game.outcome(child) is not None:
                        continue
                    raw_child = cpp_eval_nnue_raw_state(game.name, child, w_path)
                    expected_sc = -int(round(raw_child * pure_scale))
                    self.assertLessEqual(
                        abs(int(cand["score"]) - expected_sc),
                        1,
                        f"Incremental accumulator mismatch on {game.name} move {cand['move']}: got={cand['score']}, expected={expected_sc}",
                    )

            # 2. Strict 0% Heuristic proof: all-zero NNUE weights must score every non-terminal leaf EXACTLY 0
            #    even on a Xiangqi board with a +1800cp two-Rook material imbalance and a Gomoku Open-3!
            for game_name, game, st in (
                (
                    "xiangqi",
                    Xiangqi(),
                    State(
                        tuple(
                            (GENERAL if i == 9 * 9 + 4 else (-GENERAL if i == 0 * 9 + 3 else (ROOK if i in (5 * 9 + 0, 5 * 9 + 8) else 0)))
                            for i in range(90)
                        ),
                        to_move=1,
                    ),
                ),
                (
                    "gomoku",
                    ConnectN("gomoku", 15, 5),
                    State(
                        tuple(
                            (1 if i in (7 * 15 + 6, 7 * 15 + 7, 7 * 15 + 8) else (-1 if i == 2 * 15 + 2 else 0))
                            for i in range(225)
                        ),
                        to_move=1,
                    ),
                ),
            ):
                from src.neural.nnue import NNUE_SPECS
                nf, h1, nb = NNUE_SPECS[game_name]
                in_dim = 2 * h1
                zero_heads = [
                    {
                        "w2": [[0.0] * in_dim for _ in range(32)],
                        "b2": [0.0] * 32,
                        "w3": [[0.0] * 32 for _ in range(32)],
                        "b3": [0.0] * 32,
                        "w4": [0.0] * 32,
                        "b4": 0.0,
                    }
                    for _ in range(nb)
                ]
                zero_ev = NNUEEvaluator(game_name, nf, h1, nb, array("f", [0.0] * (nf * h1)), [0.0] * h1, zero_heads)
                z_path = Path(tmp) / f"zero_{game_name}.nnue"
                zero_ev.save(z_path)
                clear_nnue_cache()

                dec_z = cpp_search_move(
                    game=game,
                    state=st,
                    legal_moves=game.legal_moves(st),
                    max_depth=1,
                    timeout_seconds=10.0,
                    max_candidates=10,
                    radius=2,
                    alpha_beta=False,
                    pvs=False,
                    quiescence=False,
                    iterative_deepening=False,
                    eval_mode="pure_nnue",
                    nnue_weights=str(z_path),
                    rng=random.Random(7),
                )
                self.assertIsNotNone(dec_z)
                for cand in dec_z.metrics["candidates"]:
                    child = game.apply_move(st, tuple(cand["move"]))
                    if game.outcome(child) is not None:
                        continue
                    if game_name == "gomoku" and abs(int(cand["score"])) > 500_000_000:
                        continue  # Exact 3-ply forced win check
                    self.assertEqual(
                        int(cand["score"]),
                        0,
                        f"pure_nnue leaked heuristic eval on {game_name} move {cand['move']}: {cand['score']}",
                    )

    @unittest.skipIf(TorchNNUE is None, "PyTorch training extra is not installed")
    def test_torch_nnue_virtual_factorization_folds_exact(self):
        import torch
        from src.neural.nnue import extract_features, phase_bucket

        with tempfile.TemporaryDirectory() as tmp:
            for game, moves in (
                (Xiangqi(), ((7, 1, 7, 4), (0, 1, 2, 2), (9, 4, 8, 4))),
                (ConnectN("gomoku", 15, 5), ((7, 7), (7, 8), (8, 8), (6, 7), (9, 9))),
            ):
                st = game.initial_state()
                for mv in moves:
                    st = game.apply_move(st, mv)

                torch.manual_seed(99)
                model = TorchNNUE(game.name)
                with torch.no_grad():
                    if model.embed_psq is not None:
                        model.embed_psq.weight.normal_(0.0, 0.03)
                        model.embed_piece.weight.normal_(0.0, 0.05)
                    if model.embed_pat_shared is not None:
                        model.embed_pat_shared.weight[:243].normal_(0.0, 0.03)
                model.eval()

                fu = extract_features(game.name, st.board, st.to_move)
                ft = extract_features(game.name, st.board, -st.to_move)
                bkt = phase_bucket(game.name, st.board)
                with torch.no_grad():
                    torch_v = float(
                        model(
                            torch.tensor(fu, dtype=torch.long),
                            torch.tensor([0], dtype=torch.long),
                            torch.tensor(ft, dtype=torch.long),
                            torch.tensor([0], dtype=torch.long),
                            torch.tensor([bkt], dtype=torch.long),
                        ).item()
                    )

                out_p = Path(tmp) / f"fact_{game.name}.nnue"
                model.export(out_p)
                clear_nnue_cache()
                py_v = NNUEEvaluator.load(game.name, out_p).evaluate(st)
                cpp_v = cpp_eval_nnue_state(game.name, st, out_p)
                self.assertAlmostEqual(torch_v, py_v, places=5)
                self.assertAlmostEqual(torch_v, cpp_v, places=5)


    @unittest.skipIf(TorchNNUE is None, "PyTorch training extra is not installed")
    def test_external_elo_sha256_cache_and_parallel_pure_trainer_smoke(self):
        from scripts import evaluate_external_elo, train_parallel_pure_rl

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pure_out"
            worker = train_parallel_pure_rl.DecoupledStreamTrainer(
                stream_id="ttt_pvs_nnue",
                output_dir=out_dir,
                external_dir=Path(tmp) / "ext",
                target_hours=0.01,
                milestones=[0.0, 0.01],
                resume=False,
                seed=77,
            )
            worker.run_worker_loop(max_generations=2, skip_eval=True)
            # Verify 100% version retention: gen_0000, gen_0001, gen_0002 all preserved
            vers = sorted((out_dir / "streams" / "ttt_pvs_nnue" / "versions").glob("nnue_gen_*.nnue"))
            self.assertEqual([p.name for p in vers], ["nnue_gen_0000.nnue", "nnue_gen_0001.nnue", "nnue_gen_0002.nnue"])
            self.assertTrue((out_dir / "streams" / "ttt_pvs_nnue" / "replay_buffer.pkl").is_file())
            self.assertTrue((out_dir / "milestones" / "0h" / "nnue_ttt.nnue").is_file())

            # Verify --resume restores replay buffer and generation count cleanly
            worker2 = train_parallel_pure_rl.DecoupledStreamTrainer(
                stream_id="ttt_pvs_nnue",
                output_dir=out_dir,
                external_dir=Path(tmp) / "ext",
                target_hours=0.01,
                milestones=[0.0, 0.01],
                resume=True,
                seed=77,
            )
            self.assertEqual(worker2.gen, 2)
            self.assertGreater(len(worker2.buffer), 0)

            # Verify SHA-256 cache hits on repeated TTT Pure Neural external oracle evaluation
            rc1 = evaluate_external_elo.main(
                [
                    "--pure-neural",
                    "--milestones-dir",
                    str(out_dir / "milestones"),
                    "--output-dir",
                    str(out_dir),
                    "--games",
                    "tic_tac_toe",
                    "--games-per-anchor",
                    "2",
                ]
            )
            self.assertEqual(rc1, 0)
            cache_p = out_dir / "external_eval_cache.json"
            self.assertTrue(cache_p.is_file())
            import json
            cache1 = json.loads(cache_p.read_text(encoding="utf-8"))
            self.assertGreater(len(cache1.get("ttt", {})), 0)
            rc2 = evaluate_external_elo.main(
                [
                    "--pure-neural",
                    "--milestones-dir",
                    str(out_dir / "milestones"),
                    "--output-dir",
                    str(out_dir),
                    "--games",
                    "tic_tac_toe",
                    "--games-per-anchor",
                    "2",
                ]
            )
            self.assertEqual(rc2, 0)

    @unittest.skipIf(TorchNNUE is None, "PyTorch training extra is not installed")
    def test_xiangqi_exploring_starts_td_lambda_and_parallel_nnue_resume(self):
        from scripts import train_parallel_pure_rl
        from src.neural.cpp_bridge import make_pure_nnue_pvs_agent

        xq = Xiangqi()
        rng = random.Random(2026)
        piece_counts = []
        red_king_buckets = set()
        for _ in range(60):
            st, ply, is_sub = train_parallel_pure_rl._sample_xiangqi_exploring_start(xq, rng)
            self.assertFalse(xq.is_in_check(st.board, st.to_move))
            self.assertFalse(xq.is_in_check(st.board, -st.to_move))
            self.assertIsNone(xq.outcome(st))
            self.assertEqual(st.zobrist, cpp_compute_zobrist("xiangqi", st))
            leg = xq.legal_moves(st)
            self.assertGreaterEqual(len(leg), 2)
            cnt = 90 - st.board.count(0)
            piece_counts.append(cnt)
            g_pos = xq._find_general(st.board, 1)
            self.assertIsNotNone(g_pos)
            red_king_buckets.add((g_pos[0] - 7) * 3 + (g_pos[1] - 3))

        # Verify coverage across full-board openings, piece-odds, and <=12-piece endgames + multiple king buckets
        self.assertTrue(any(c == 32 for c in piece_counts))
        self.assertTrue(any(29 <= c <= 31 for c in piece_counts))
        self.assertTrue(any(c <= 12 for c in piece_counts))
        self.assertGreaterEqual(len(red_king_buckets), 4)

        # Verify C++17 Pure NNUE search works cleanly on an endgame exploring start
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "xq_par_out"
            worker = train_parallel_pure_rl.DecoupledStreamTrainer(
                stream_id="xiangqi_pvs_nnue",
                output_dir=out_dir,
                external_dir=Path(tmp) / "ext",
                target_hours=0.05,
                milestones=[0.0, 0.05],
                resume=False,
                seed=99,
                device_str="cpu",
                episode_workers=2,
            )
            # Keep smoke run fast (2 games/gen on 2 torch-free C++ workers, depth=2)
            worker.games_per_gen = 2
            worker.pvs_depth = 2
            worker.boost_prob = 0.0
            worker.run_worker_loop(max_generations=2, skip_eval=True)

            vers = sorted((out_dir / "streams" / "xiangqi_pvs_nnue" / "versions").glob("nnue_gen_*.nnue"))
            self.assertEqual([p.name for p in vers], ["nnue_gen_0000.nnue", "nnue_gen_0001.nnue", "nnue_gen_0002.nnue"])
            self.assertIsNone(worker._episode_pool)
            self.assertGreater(len(worker.buffer), 0)
            # Verify EMA state persisted and restored cleanly on resume
            worker2 = train_parallel_pure_rl.DecoupledStreamTrainer(
                stream_id="xiangqi_pvs_nnue",
                output_dir=out_dir,
                external_dir=Path(tmp) / "ext",
                target_hours=0.05,
                milestones=[0.0, 0.05],
                resume=True,
                seed=99,
                device_str="cpu",
                episode_workers=2,
            )
            self.assertEqual(worker2.gen, 2)
            self.assertIsNotNone(worker2.ema_model)
            bot = make_pure_nnue_pvs_agent(xq, max_candidates=16, quiescence=True, nnue_weights=str(vers[-1]))
            end_st, _, _ = train_parallel_pure_rl._sample_xiangqi_exploring_start(xq, random.Random(7))
            dec = bot.select_move(end_st, xq.legal_moves(end_st), {"depth": 2, "timeout_seconds": 10.0}, random.Random(7))
            self.assertIn(dec.move, xq.legal_moves(end_st))





    def test_xiangqi_zobrist_repetition_and_rook_escape(self):

        xq = Xiangqi()

        # 1. Exact 64-bit SplitMix64 Zobrist parity between Python Xiangqi and C++17 engine
        st = xq.initial_state()
        self.assertEqual(st.zobrist, cpp_compute_zobrist("xiangqi", st))
        for mv in ((7, 1, 7, 4), (0, 1, 2, 2), (9, 1, 7, 2), (0, 0, 0, 1)):
            st = xq.apply_move(st, mv)
            self.assertEqual(st.zobrist, xq.compute_zobrist(st.board, st.to_move))
            self.assertEqual(st.zobrist, cpp_compute_zobrist("xiangqi", st))

        # 2. C++17 PVS receives state.history and avoids blundering a won (+900cp) game into 3-fold repetition
        start_b = [0] * 90
        start_b[9 * 9 + 4] = GENERAL
        start_b[0 * 9 + 3] = -GENERAL
        start_b[4 * 9 + 0] = ROOK
        start_b[7 * 9 + 8] = CANNON
        sz0 = xq.compute_zobrist(start_b, 1)
        s_cur = State(tuple(start_b), to_move=1, zobrist=sz0, history=(sz0,))
        for mv in (
            (4, 0, 6, 0),  # target_pos #1 (Red Rook at 6,0; Black to move, Gen at 0,3)
            (0, 3, 1, 3),
            (6, 0, 5, 0),  # cur_pos #1
            (1, 3, 0, 3),
            (5, 0, 6, 0),  # target_pos #2!
            (0, 3, 1, 3),
            (6, 0, 5, 0),  # cur_pos #2 (ongoing, count=2 < 3)
            (1, 3, 0, 3),
        ):
            s_cur = xq.apply_move(s_cur, mv)
        self.assertIsNone(xq.outcome(s_cur))
        self.assertEqual(xq.outcome(xq.apply_move(s_cur, (5, 0, 6, 0))), 0)  # Repeating (5,0)->(6,0) causes instant draw!

        pvs_bot = MinimaxAgent(
            xq, max_candidates=16, alpha_beta=True, pvs=True, quiescence=True, eval_mode="nnue", use_cpp=True
        )
        dec_rep = pvs_bot.select_move(s_cur, xq.legal_moves(s_cur), {"depth": 3, "timeout_seconds": 10}, random.Random(42))
        self.assertNotEqual(dec_rep.move, (5, 0, 6, 0), "C++17 PVS blundered a won +900cp game into 3-fold repetition!")
        self.assertNotEqual(xq.outcome(xq.apply_move(s_cur, dec_rep.move)), 0)

        # 3. C++17 xq_generate_candidates protects attacked own Rook with quiet escapes (not pruned out!)
        atk_b = list(INITIAL_BOARD)
        atk_b[9 * 9 + 0] = 0
        atk_b[5 * 9 + 3] = ROOK       # Red Rook exposed on file 3 (off General's file 4)
        atk_b[0 * 9 + 1] = 0
        atk_b[3 * 9 + 2] = -HORSE     # Black Horse attacking (5, 3) via empty leg (4, 2)
        atk_z = xq.compute_zobrist(atk_b, 1)
        atk_st = State(tuple(atk_b), to_move=1, zobrist=atk_z, history=(atk_z,))
        atk_legal = xq.legal_moves(atk_st)
        d1_cpp = pvs_bot.select_move(atk_st, atk_legal, {"depth": 1, "timeout_seconds": 10}, random.Random(1))
        cpp_cands = [tuple(c["move"]) for c in d1_cpp.metrics["candidates"]]
        rook_quiet_escapes = [m for m in cpp_cands if m[0] == 5 and m[1] == 3 and atk_b[m[2] * 9 + m[3]] == 0]
        self.assertGreaterEqual(len(rook_quiet_escapes), 6, f"Attacked Rook escapes pruned in C++: {cpp_cands}")
        d2_cpp = pvs_bot.select_move(atk_st, atk_legal, {"depth": 2, "timeout_seconds": 10}, random.Random(1))
        self.assertEqual((d2_cpp.move[0], d2_cpp.move[1]), (5, 3), f"C++17 PVS failed to save attacked Rook: {d2_cpp.move}")


