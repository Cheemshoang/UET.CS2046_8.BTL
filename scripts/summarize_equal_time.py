"""Validate the raw games and generate the two benchmark tables as CSV files."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import random
from statistics import mean, quantiles

from src.games.registry import create_game


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def summarize(source, output, balanced=False):
    pairs, timing, openings = defaultdict(dict), defaultdict(list), {}
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            name, budget, opening = (row[key] for key in ("game", "budget_ms", "opening_id"))
            key = (name, budget, *row["matchup"])
            openings.setdefault((name, opening), row["opening"])
            if openings[name, opening] != row["opening"]:
                raise ValueError("Opening differs across games")
            game, states = create_game({"name": name}), []
            state = game.initial_state()
            for move in row["opening"]:
                state = game.apply_move(state, tuple(move))
            for move in row["moves"]:
                engine = row["engines"][0 if state.to_move == 1 else 1]
                if move["engine"] != engine or move["side"] != state.to_move:
                    raise ValueError("Incorrect side in move log")
                state = game.apply_move(state, tuple(move["move"]))
                states.append((engine, move["elapsed_ms"]))
            expected = 0 if row["reason"] == "ply_limit" else game.outcome(state)
            if expected is None or expected != row["result"]:
                raise ValueError("Replay result disagrees with log")
            color = 1 if row["engines"][0] == row["matchup"][0] else -1
            pair = pairs[key].setdefault(opening, {})
            if color in pair:
                raise ValueError("Duplicate game")
            pair[color] = (row["result"] * color, states)
    common_openings = None
    if balanced:
        game_names = {key[0] for key in pairs}
        budgets = {key[1] for key in pairs}
        matchups = {key[2:] for key in pairs}
        if len(pairs) != len(game_names) * len(budgets) * len(matchups):
            raise ValueError("Some benchmark conditions have no games")
        common_openings = set.intersection(
            *({opening for opening, pair in games.items() if len(pair) == 2}
              for games in pairs.values())
        )
    strength, rng = [], random.Random(902017)
    for key, games in sorted(pairs.items()):
        scores = []
        wins = draws = losses = 0
        for opening, pair in games.items():
            if len(pair) != 2 or (common_openings is not None and opening not in common_openings):
                continue
            scores.append(mean((result + 1) / 2 for result, _ in pair.values()))
            for result, moves in pair.values():
                wins += result == 1
                draws += result == 0
                losses += result == -1
                for engine, elapsed in moves:
                    timing[key[0], key[1], engine].append(elapsed)
        if not scores:
            continue
        if len(scores) >= 2:
            samples = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(10000))
            low, high = samples[249] * 100, samples[9749] * 100
        else:
            low = high = None
        strength.append((*key, len(scores), wins, draws, losses, mean(scores) * 100, low, high))
    efficiency = [(*key, len(values), mean(values),
                   quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0],
                   100 * sum(value > key[1] for value in values) / len(values))
                  for key, values in sorted(timing.items())]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "playing_strength.csv",
              ("game", "budget_ms", "engine", "opponent", "opening_pairs", "wins", "draws", "losses",
               "score_pct", "ci95_low_pct", "ci95_high_pct"), strength)
    write_csv(output / "computational_efficiency.csv",
              ("game", "budget_ms", "engine", "moves", "mean_ms", "p95_ms", "over_budget_pct"), efficiency)
    print(f"Validated {sum(row[4] * 2 for row in strength)} games in complete opening pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    summarize(args.source, args.output, args.balanced)
