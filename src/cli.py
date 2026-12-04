import argparse
import multiprocessing
import sys

from src.simulation.config import default_config, load_configs
from src.simulation.experiment import run_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run Python AI bots or start the live demo web server")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Simulate matches offline and export HTML/CSV reports")
    run.add_argument("config", nargs="?", help="JSON match or sweep configuration file")
    run.add_argument(
        "--game",
        choices=["tic_tac_toe", "gomoku", "xiangqi", "all"],
        help="Board for the built-in two-bot preset",
    )
    run.add_argument(
        "--opponent",
        choices=["minimax", "mcts", "random", "pvs_nnue", "gumbel_resnet"],
        help="Opponent preset (default: minimax)",
    )
    run.add_argument("--output", default="runs", help="Output parent directory (default: runs)")
    run.add_argument("--jobs", type=int, default=1, help="Number of parallel match workers (default: 1)")

    serve = commands.add_parser("serve", help="Start local web server for PvE / PvP / EvE demo")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")

    cmp_mm = commands.add_parser(
        "compare-minimax",
        help="Compare pure Minimax and Alpha-Beta pruning on identical board states",
    )
    cmp_mm.add_argument("config", nargs="?", help="Optional JSON case file (default: built-in 3-game suite)")
    cmp_mm.add_argument("--output", default="runs", help="Output parent directory (default: runs)")
    cmp_mm.add_argument("--repeats", type=int, default=3, help="Timing repeats per state (default: 3)")

    ver_ttt = commands.add_parser(
        "verify-ttt",
        help="Exhaustively verify non-loss against all legal opponent replies on 3x3 Tic-Tac-Toe",
    )
    ver_ttt.add_argument("--seed", type=int, default=42, help="Per-state RNG seed (default: 42)")
    ver_ttt.add_argument("--iterations", type=int, help="Optional single MCTS iteration budget to verify")
    ver_ttt.add_argument("--rollout", choices=["random", "heuristic"], help="Optional MCTS rollout policy")
    ver_ttt.add_argument("--c", type=float, default=1.4, help="Exploration constant c (default: 1.4)")
    ver_ttt.add_argument("--output", default="runs", help="Output parent directory (default: runs)")

    args = parser.parse_args(argv)

    if args.command == "serve":
        from src.web.server import run_server
        try:
            run_server(host=args.host, port=args.port)
        except OSError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0

    if args.command == "compare-minimax":
        from src.analysis.minimax_compare import run_minimax_comparison
        try:
            summary_csv = run_minimax_comparison(args.config, output=args.output, repeats=args.repeats)
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        print(f"Matched-position comparison: {summary_csv}")
        return 0

    if args.command == "verify-ttt":
        from src.analysis.verify_ttt import run_ttt_verification
        try:
            suite = None
            if args.iterations is not None or args.rollout is not None:
                iters = args.iterations if args.iterations is not None else 1000
                pol = args.rollout or "random"
                suite = [{
                    "label": f"MCTS UCT ({pol}, c={args.c:g}, iter={iters})",
                    "strategy": "mcts",
                    "params": {"c": args.c, "rollout_policy": pol},
                    "budget": {"iterations": iters},
                }]
            csv_path = run_ttt_verification(suite=suite, seed=args.seed, output=args.output)
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        print(f"Tic-Tac-Toe non-loss verification: {csv_path}")
        return 0

    if args.config and (args.game or args.opponent):
        parser.error("Choose a config file OR preset options --game/--opponent")
    try:
        if args.config:
            configs = load_configs(args.config)
        else:
            names = ["tic_tac_toe", "gomoku", "xiangqi"] if args.game == "all" else [args.game or "tic_tac_toe"]
            configs = [default_config(name, args.opponent or "minimax") for name in names]
        report = run_experiment(configs, args.output, jobs=args.jobs)
    except (ValueError, TypeError, KeyError, ImportError, AttributeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Offline replay: {report}")
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
