"""Render readable result tables and the user-selected milestone loss log."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SHORT = {'Alpha-beta': 'AB', 'MCTS': 'MCTS', 'PVS Heuristic': 'PVS-H', 'Pure NNUE': 'NNUE'}
BUDGETS = (200, 500, 1000)


def pure_result(row):
    """Orient a direct PVS pairing toward the learned evaluator."""
    assert {row['engine'], row['opponent']} == {'Pure NNUE', 'PVS Heuristic'}
    w, d, l = (int(row[k]) for k in ('wins', 'draws', 'losses'))
    if row['engine'] != 'Pure NNUE':
        w, l = l, w
    return w, d, l, 100 * (w + d / 2) / (w + d + l)


def loss_points(path):
    points = {}
    with path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            generation = int(row['generation'])
            # Generation-zero losses are untrained placeholders; repeated TTT rows are one checkpoint.
            if generation > 0:
                key = (row['game'], generation, float(row['actual_train_hours']))
                value = float(row['nnue_loss'])
                assert key not in points or points[key] == value
                points[key] = value
    return sorted((*key, value) for key, value in points.items())


def tabular(name, header, rows, cols='lrrr'):
    text = '\\begin{tabular}{@{}' + cols + '@{}}\n\\toprule\n'
    text += ' & '.join(header) + r' \\' + '\n\\midrule\n'
    text += '\n'.join(' & '.join(map(str, row)) + r' \\' for row in rows)
    text += '\n\\bottomrule\n\\end{tabular}\n'
    (ROOT / f'paper/tables/{name}.tex').write_text(text, encoding='utf-8')


def main():
    with (ROOT / 'paper/data/equal_time_statistics.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 108
    for r in rows:
        assert sum(int(r[k]) for k in ('wins', 'draws', 'losses')) == int(r['games'])
    for game in ('gomoku', 'xiangqi'):
        internal = [r for r in rows if r['source'] == 'internal' and r['game'] == game]
        pairs = sorted({(r['engine'], r['opponent']) for r in internal})
        cells = []
        for a, b in pairs:
            values = []
            for ms in BUDGETS:
                r, = [r for r in internal if (r['engine'], r['opponent'], int(r['budget_ms'])) == (a, b, ms)]
                values.append(f"{r['wins']}/{r['draws']}/{r['losses']}; {float(r['score_pct']):.1f}")
            cells.append([f'{SHORT[a]}--{SHORT[b]}', *values])
        tabular(f'equal_internal_{game}', ['Pair', '200 ms', '500 ms', '1000 ms'], cells)
        external = [r for r in rows if r['source'] == 'external' and r['game'] == game]
        cells = []
        for a, b in sorted({(r['engine'], r['opponent']) for r in external}):
            values = []
            for ms in BUDGETS:
                r, = [r for r in external if (r['engine'], r['opponent'], int(r['budget_ms'])) == (a, b, ms)]
                values.append(f"{float(r['score_pct']):.1f}")
            cells.append([f'{SHORT[a]} / {b}', *values])
        tabular(f'equal_external_{game}', ['Engine / reference', '200 ms', '500 ms', '1000 ms'], cells)
    pure = []
    for game in ('gomoku', 'xiangqi'):
        for ms in BUDGETS:
            r, = [r for r in rows if r['source'] == 'internal' and r['game'] == game
                  and int(r['budget_ms']) == ms and {r['engine'], r['opponent']} == {'Pure NNUE', 'PVS Heuristic'}]
            w, d, l, score = pure_result(r)
            pure.append([game.title(), ms, f'{w}/{d}/{l}', f'{score:.1f}'])
    tabular('equal_pure_vs_pvs', ['Game', 'ms/move', 'W/D/L', r'Score (\%)'], pure, 'lrlr')
    points = loss_points(ROOT / 'docs/milestones_summary.csv')
    fig, ax = plt.subplots(figsize=(3.5, 2.4), layout='constrained')
    for game, label, color in [('tic_tac_toe', 'Tic-tac-toe', '#009E73'),
                                ('gomoku', 'Gomoku', '#0072B2'), ('xiangqi', 'Xiangqi', '#D55E00')]:
        selected = [p for p in points if p[0] == game]
        ax.plot([p[2] for p in selected], [p[3] for p in selected], 'o-', ms=3, lw=1, color=color, label=label)
    ax.set(xlabel='Actual cumulative training time (hours)', ylabel='Logged NNUE loss', xlim=(0, 25), ylim=(0, .12))
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.legend(fontsize=7)
    ax.grid(alpha=.2)
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'paper/figures/training_loss.{ext}', dpi=180)
    plt.close(fig)
    print(f'Wrote 5 tabular files and loss curve from {len(points)} unique trained checkpoints.')


if __name__ == '__main__':
    main()
