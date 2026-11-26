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
        choices=["minimax", "mcts", "random"],
        help="Minimax opponent (default: minimax)",
    )
    run.add_argument("--output", default="runs", help="Output parent directory (default: runs)")
    run.add_argument("--jobs", type=int, default=1, help="Number of parallel match workers (default: 1)")

    serve = commands.add_parser("serve", help="Start local web server for PvE / PvP / EvE demo")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")

    args = parser.parse_args(argv)

    if args.command == "serve":
        from src.web.server import run_server
        try:
            run_server(host=args.host, port=args.port)
        except OSError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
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
