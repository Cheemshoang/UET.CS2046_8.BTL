"""Sequential opening-position cost calibration; not a playing-strength test."""

import csv
import hashlib
import json
import platform
import random
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from src.games.xiangqi import Xiangqi
from src.strategies.mcts import MCTSAgent
from src.strategies.minimax import MinimaxAgent


def main():
    output = Path('paper/data/xiangqi_cost')
    output.mkdir(parents=True, exist_ok=True)
    game, state, positions = Xiangqi(max_halfmoves=120), Xiangqi().initial_state(), []
    rng = random.Random(70042)
    for ply in range(9):
        if ply in (0, 4, 8):
            positions.append({'ply': ply, 'state': asdict(state), 'object': state})
        if ply < 8:
            state = game.apply_move(state, rng.choice(game.legal_moves(state)))
    assert len({p['object'] for p in positions}) == 3
    models = [
        ('alpha_beta_d3', MinimaxAgent,
         {'alpha_beta': True, 'move_ordering': True, 'use_tt': True,
          'iterative_deepening': False, 'max_candidates': 16},
         {'depth': 3, 'timeout_seconds': 120}),
        ('random_i64_r8', MCTSAgent,
         {'c': 1.4, 'uct_variant': 'standard', 'rollout_policy': 'random',
          'max_rollout_steps': 8}, {'iterations': 64}),
        ('heuristic_i64_r8', MCTSAgent,
         {'c': 1.4, 'uct_variant': 'standard', 'rollout_policy': 'heuristic',
          'max_rollout_steps': 8}, {'iterations': 64}),
        ('heuristic_i30_r60', MCTSAgent,
         {'c': 1.4, 'uct_variant': 'standard', 'rollout_policy': 'heuristic',
          'max_rollout_steps': 60}, {'iterations': 30}),
    ]
    metadata = {
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'python': platform.python_version(), 'platform': platform.platform(),
        'game': {'name': 'xiangqi', 'max_halfmoves': 120},
        'corpus_seed': 70042, 'decision_rng_reset': 42, 'repeats': 3,
        'positions': [{k: v for k, v in p.items() if k != 'object'} for p in positions],
        'models': [{'label': label, 'params': params, 'budget': budget}
                   for label, _, params, budget in models],
        'scope': 'Three fixed opening positions; sequential decisions; no game W/D/L.',
    }
    (output / 'protocol.json').write_text(json.dumps(metadata, indent=2) + '\n')
    rows = []
    with (output / 'decisions.jsonl').open('w') as raw:
        for position, saved in enumerate(positions):
            state = saved['object']
            legal = game.legal_moves(state)
            for label, factory, params, budget in models:
                for repeat in range(3):
                    agent = factory(game, **params)
                    started = time.perf_counter()
                    decision = agent.select_move(state, legal, budget, random.Random(42))
                    elapsed = (time.perf_counter() - started) * 1000
                    assert decision.move in legal
                    game.apply_move(state, decision.move)
                    metrics = decision.metrics
                    if 'iterations' in metrics:
                        assert metrics['iterations'] == budget['iterations']
                        assert sum(c['visits'] for c in metrics['candidates']) == metrics['iterations']
                    revisited = any(c.get('visits', 0) > 1 for c in metrics['candidates'])
                    row = {'position': position, 'ply': saved['ply'], 'model': label,
                           'repeat': repeat, 'legal_moves': len(legal), 'ms': elapsed,
                           'nodes': metrics['nodes'], 'root_revisited': revisited}
                    rows.append(row)
                    raw.write(json.dumps({**row, 'move': decision.move, 'metrics': metrics}) + '\n')
                    raw.flush()
                    print(label, 'ply', saved['ply'], 'repeat', repeat, 'ms', round(elapsed, 2),
                          'root_revisited', revisited, flush=True)
    summary = []
    for label, _, _, _ in models:
        selected = [r for r in rows if r['model'] == label]
        assert len(selected) == 9
        medians = [statistics.median(r['ms'] for r in selected if r['position'] == p) for p in range(3)]
        summary.append({'model': label, 'positions': 3, 'repeats': 3,
                        'mean_median_ms': statistics.mean(medians),
                        'min_position_median_ms': min(medians), 'max_position_median_ms': max(medians)})
    with (output / 'cost.csv').open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    raw_hash = hashlib.sha256((output / 'decisions.jsonl').read_bytes()).hexdigest()
    (output / 'summary.json').write_text(json.dumps({'models': summary, 'raw_sha256': raw_hash}, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
