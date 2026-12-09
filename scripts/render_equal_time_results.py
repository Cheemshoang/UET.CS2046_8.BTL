"""Build the three paper comparisons from the frozen equal-time match logs."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'output/equal64918948'
ENGINES = ['Alpha-beta', 'MCTS', 'PVS Heuristic', 'Pure NNUE']
SHORT = {'Alpha-beta': 'AB', 'MCTS': 'MCTS', 'PVS Heuristic': 'PVS-H', 'Pure NNUE': 'NNUE'}


def interval(strata, seed=902017):
    """Resample opening pairs within each run, preserving its sample size."""
    rng = np.random.default_rng(seed)
    total = sum(len(x) for x in strata)
    samples = sum(rng.choice(x, (10000, len(x))).sum(axis=1) for x in strata) / total
    return np.percentile(samples, [2.5, 97.5]).tolist()


def collect():
    groups = defaultdict(dict)
    counts = defaultdict(int)

    def add(row, batch, external):
        game, ms = row['game'], row['budget_ms']
        assert row['reason'] in ('normal', 'ply_limit')
        assert row['result'] in (-1, 0, 1)
        if external:
            engine = row['engine']
            opponent = (Path(row['anchor']).stem.upper().replace('EULRING16', 'EULRING 2016').replace('PELA23', 'PELA 2023').replace('CARBON17', 'CARBON 2017') if game == 'gomoku'
                        else f"FSF {row['anchor_elo']}")
            side, score = row['side'], row['score']
            assert score == (1 + row['result'] * side) / 2
        else:
            engine, opponent = row['matchup']
            side = 1 if row['engines'][0] == engine else -1
            assert set(row['engines']) == {engine, opponent}
            score = (1 + row['result'] * side) / 2
        key = ('external' if external else 'internal', game, ms, engine, opponent)
        pair = groups[key].setdefault((batch, row['opening_id']), {})
        assert side not in pair, ('Duplicate game', key, batch, row['opening_id'])
        pair[side] = (score, row['opening'])
        counts[key[0]] += 1

    for p in sorted(DATA.glob('*/games.jsonl.gz')):
        with gzip.open(p, 'rt') as f:
            for line in f:
                add(json.loads(line), p.parent.name, False)
    for p in sorted(DATA.glob('*.tar.gz')):
        with tarfile.open(p) as archive:
            # The 200-ms archive also contains a duplicate compressed copy.
            for member in archive.getmembers():
                if member.name.endswith('/games.jsonl'):
                    with archive.extractfile(member) as f:
                        for line in f:
                            add(json.loads(line), member.name, True)
    assert dict(counts) == {'internal': 5400, 'external': 7200}, counts
    rows = []
    for key, pairs in sorted(groups.items()):
        strata, scores = defaultdict(list), []
        for (batch, _), pair in pairs.items():
            assert set(pair) == {-1, 1}, ('Incomplete opening pair', key)
            assert pair[-1][1] == pair[1][1], ('Opening mismatch', key)
            values = [pair[s][0] for s in (-1, 1)]
            scores.extend(values)
            strata[batch].append(sum(values) / 2)
        low, high = interval(list(strata.values()))
        rows.append(dict(zip(('source', 'game', 'budget_ms', 'engine', 'opponent'), key),
                         games=len(scores), opening_pairs=len(pairs),
                         wins=scores.count(1), draws=scores.count(.5), losses=scores.count(0),
                         score_pct=100 * np.mean(scores), ci95_low_pct=100 * low,
                         ci95_high_pct=100 * high))
    assert len([r for r in rows if r['source'] == 'internal']) == 36
    assert len([r for r in rows if r['source'] == 'external']) == 72
    assert all(r['games'] == (150 if r['source'] == 'internal' else 100) for r in rows)
    return rows


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'paper/figures/{name}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def draw(rows, source, name, pure_only=False):
    selected = [r for r in rows if r['source'] == source and
                (not pure_only or {r['engine'], r['opponent']} == {'PVS Heuristic', 'Pure NNUE'})]
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 5.6 if source == 'external' else 4.7),
                             sharex=True, layout='constrained')
    for i, game in enumerate(('gomoku', 'xiangqi')):
        for j, ms in enumerate((200, 500, 1000)):
            ax = axes[i, j]
            subset = [dict(r) for r in selected if r['game'] == game and r['budget_ms'] == ms]
            if pure_only:
                for r in subset:
                    if r['engine'] != 'Pure NNUE':
                        r['score_pct'] = 100 - r['score_pct']
                        r['ci95_low_pct'], r['ci95_high_pct'] = 100-r['ci95_high_pct'], 100-r['ci95_low_pct']
                        r['wins'], r['losses'] = r['losses'], r['wins']
            ys = np.arange(len(subset))
            for y, r in zip(ys, subset):
                ax.errorbar(r['score_pct'], y, xerr=[[max(0, r['score_pct']-r['ci95_low_pct'])],
                            [max(0, r['ci95_high_pct']-r['score_pct'])]], fmt='o', capsize=3,
                            color='#0072B2', markersize=4)
                if source == 'internal':
                    ax.text(103, y, f"{r['wins']}/{r['draws']}/{r['losses']}", va='center', fontsize=8)
            labels = [(f"{SHORT[r['engine']]} vs {SHORT[r['opponent']]}" if source == 'internal'
                       else f"{SHORT[r['engine']]} vs {r['opponent']}") for r in subset]
            if pure_only:
                labels = ['NNUE vs PVS-H'] * len(subset)
                r = subset[0]
                ax.text(.5, .82, f"Score {r['score_pct']:.1f}% [{r['ci95_low_pct']:.1f}, {r['ci95_high_pct']:.1f}]",
                        transform=ax.transAxes, ha='center', fontsize=9)
            ax.set_yticks(ys, labels, fontsize=8)
            ax.set_ylim(len(subset)-.5, -.5)
            ax.set_xlim(0, 100)
            ax.axvline(50, ls='--', color='.65', lw=.8)
            ax.grid(axis='x', alpha=.2)
            ax.set_title(f"{'Gomoku' if game == 'gomoku' else 'Xiangqi'} | {ms} ms/move", fontsize=10)
            if i == 1:
                ax.set_xlabel('Score (%) with 95% paired bootstrap CI', fontsize=8)
    save(fig, name)


def main():
    rows = collect()
    out = ROOT / 'paper/data/equal_time_statistics.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw(rows, 'internal', 'equal_internal')
    draw(rows, 'internal', 'equal_pure_vs_pvs', pure_only=True)
    # Split external charts by game for legibility in the paper and slides.
    for game in ('gomoku', 'xiangqi'):
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.2), sharex=True, layout='constrained')
        for ax, ms in zip(axes, (200, 500, 1000)):
            subset = [r for r in rows if r['source'] == 'external' and r['game'] == game and r['budget_ms'] == ms]
            for y, r in enumerate(subset):
                ax.errorbar(r['score_pct'], y, xerr=[[max(0, r['score_pct']-r['ci95_low_pct'])],
                            [max(0, r['ci95_high_pct']-r['score_pct'])]], fmt='o', capsize=2,
                            color=('#0072B2' if r['engine'] != 'Pure NNUE' else '#D55E00'), markersize=4)
            ax.set_yticks(range(len(subset)), [f"{SHORT[r['engine']]} / {r['opponent']}" for r in subset], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(-2, 102)
            ax.axvline(50, color='.6', ls='--', lw=.8)
            ax.grid(axis='x', alpha=.2)
            ax.set_title(f'{game.title()} | {ms} ms/move', fontsize=10)
            ax.set_xlabel('Score (%) with 95% paired bootstrap CI', fontsize=8)
        save(fig, f'equal_external_{game}')
    for r in rows:
        if {r['engine'],r['opponent']} == {'PVS Heuristic','Pure NNUE'}:
            print(json.dumps(r))
    print('Validated counts, results, paired openings and side balance for 12,600 records; no move replay.')


if __name__ == '__main__':
    main()
