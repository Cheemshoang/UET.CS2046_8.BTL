"""Measure minimax and alpha-beta on the same positions from E1 pilot replays."""

import csv
import json
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from src.games.registry import create_game
from src.strategies.minimax import MinimaxAgent


def main():
    rows, corpus = [], []
    for name, folder, plies, depth in (
        ('tic_tac_toe', 'pilot-e1-ttt', {0, 2, 4, 6}, 9),
        ('gomoku', 'pilot-e1-gomoku', {0, 4, 8, 12, 16, 20}, 3),
    ):
        run = max((p for p in (Path('runs/paper') / folder).iterdir() if p.is_dir()),
                  key=lambda p: p.stat().st_mtime)
        matches = [json.loads(s) for s in (run / 'games.jsonl').read_text(encoding='utf-8').splitlines()]
        if len(matches) != 2 or any(m['reason'] != 'normal' for m in matches):
            raise ValueError('A clean two-game E1 pilot is required')
        positions, seen = [], set()
        game = create_game(matches[0]['game'])
        for match in matches:
            state = game.initial_state()
            for ply, turn in enumerate(match['moves']):
                key = (state.board, state.to_move)
                if ply in plies and key not in seen and game.outcome(state) is None:
                    seen.add(key)
                    positions.append(state)
                    corpus.append({'game': name, 'position': len(positions) - 1,
                                   'source_run': run.as_posix(), 'seed': match['seed'],
                                   'ply': ply, 'state': asdict(state)})
                state = game.apply_move(state, turn['move'])
        for index, state in enumerate(positions):
            scores = {}
            for enabled in (False, True):
                agent = MinimaxAgent(game, alpha_beta=enabled, move_ordering=True,
                                     max_candidates=8, radius=1, use_tt=False,
                                     iterative_deepening=False)
                elapsed, nodes, cutoffs = [], [], []
                for _ in range(3):
                    started = time.perf_counter()
                    decision = agent.select_move(state, game.legal_moves(state),
                                                 {'depth': depth, 'timeout_seconds': 120}, random.Random(42))
                    elapsed.append((time.perf_counter() - started) * 1000)
                    nodes.append(decision.metrics['nodes'])
                    cutoffs.append(decision.metrics['cutoffs'])
                assert len(set(nodes)) == len(set(cutoffs)) == 1
                scores[enabled] = {tuple(c['move']): c['score'] for c in decision.metrics['candidates']}
                rows.append({'game': name, 'position': index, 'depth': depth,
                             'alpha_beta': enabled, 'nodes': nodes[0], 'cutoffs': cutoffs[0],
                             'median_ms': statistics.median(elapsed), 'repeats': 3})
            assert scores[False] == scores[True], 'Pruning changed a root candidate value'
        print(name, 'positions', len(positions), flush=True)
    summary = []
    for name in ('tic_tac_toe', 'gomoku'):
        for enabled in (False, True):
            selected = [r for r in rows if r['game'] == name and r['alpha_beta'] == enabled]
            summary.append({'game': name, 'alpha_beta': enabled, 'positions': len(selected),
                            'depth': selected[0]['depth'],
                            'mean_nodes': statistics.mean(r['nodes'] for r in selected),
                            'mean_cutoffs': statistics.mean(r['cutoffs'] for r in selected),
                            'mean_median_ms': statistics.mean(r['median_ms'] for r in selected)})
    for name in ('tic_tac_toe', 'gomoku'):
        pair = [r for r in summary if r['game'] == name]
        assert pair[1]['mean_nodes'] < pair[0]['mean_nodes']
    data = Path('paper/data')
    with (data / 'search_cost.csv').open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (data / 'search_corpus.json').write_text(json.dumps(corpus, indent=2) + '\n', encoding='utf-8')
    (data / 'search_cost_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
