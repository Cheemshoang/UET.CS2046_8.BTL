import argparse
import multiprocessing
import sys

from src.simulation.config import default_config, load_config
from src.simulation.experiment import run_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run two Python bots and export an offline HTML replay")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Simulate matches without a server")
    run.add_argument("config", nargs="?", help="JSON match configuration")
    run.add_argument("--game", choices=["tic_tac_toe", "gomoku", "all"], help="Board for the built-in two-bot preset")
    run.add_argument("--opponent", choices=["minimax", "mcts"], help="Minimax opponent (default: minimax)")
    run.add_argument("--output", default="runs", help="Output parent directory (default: runs)")
    compare = commands.add_parser("compare-minimax", help="Compare pruning on identical positions")
    compare.add_argument("config")
    compare.add_argument("--output", default="runs")
    sweep = commands.add_parser("sweep", help="Sweep MCTS parameters with paired seeds and figures")
    sweep.add_argument("config")
    sweep.add_argument("--output", default="runs")
    sweep.add_argument("--pilot", action="store_true", help="Use two swapped-side games per configuration")
    sweep.add_argument("--dry-run", action="store_true", help="Validate and print run size without simulations")
    args = parser.parse_args(argv)
    if args.command == "run" and args.config and (args.game or args.opponent):
        parser.error("Choose a config file OR preset options --game/--opponent")
    try:
        if args.command == "sweep":
            from src.simulation.sweep import load_sweep, run_sweep
            if args.dry_run:
                configs, player = load_sweep(args.config, args.pilot)
                print(f"{len(configs)} configurations, {sum(c['games'] for c in configs)} games; target player {player}")
            else:
                print(f"Offline sweep report: {run_sweep(args.config, args.output, args.pilot)}")
            return 0
        if args.command == "compare-minimax":
            from src.analysis.minimax import compare_minimax
            print(f"Comparison: {compare_minimax(args.config, args.output)}")
            return 0
        if args.config:
            configs = [load_config(args.config)]
        else:
            names = ["tic_tac_toe", "gomoku"] if args.game == "all" else [args.game or "tic_tac_toe"]
            configs = [default_config(name, args.opponent or "minimax") for name in names]
        report = run_experiment(configs, args.output)
    except (ValueError, TypeError, KeyError, ImportError, AttributeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Offline replay: {report}")
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
