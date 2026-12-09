"""Render result tables and the matching Pure-RL milestone evaluations."""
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


def evaluation_points(path):
    points = {}
    with path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            milestone = float(row['milestone'].removesuffix('h'))
            if milestone <= 8.5:
                assert milestone not in points
                score = float(row['external_score_pct'])
                assert 0 <= score <= 100
                points[milestone] = (float(row['pure_train_hours']), score, int(row['generation']))
    return [(milestone, *values) for milestone, values in sorted(points.items())]


def tabular(name, header, rows, cols='lrrr'):
    text = '\\begin{tabular}{@{}' + cols + '@{}}\n\\toprule\n'
    text += ' & '.join(header) + r' \\' + '\n\\midrule\n'
    text += '\n'.join(' & '.join(map(str, row)) + r' \\' for row in rows)
    text += '\n\\bottomrule\n\\end{tabular}\n'
    (ROOT / f'paper/tables/{name}.tex').write_text(text, encoding='utf-8')


def slide_tables(rows):
    for game in ('gomoku', 'xiangqi'):
        selected = [r for r in rows if r['source'] == 'internal' and r['game'] == game]
        cells = []
        for a, b in sorted({(r['engine'], r['opponent']) for r in selected}):
            values = []
            for ms in BUDGETS:
                r, = [r for r in selected if (r['engine'], r['opponent'], int(r['budget_ms'])) == (a, b, ms)]
                value = f"{float(r['score_pct']):.1f}"
                values.append(r'\textbf{' + value + '}' if (a, b) == ('Alpha-beta', 'MCTS') else value)
            cells.append([f"{SHORT[a]}--{SHORT[b]}", *values])
        tabular(f'slides_internal_{game}', ['Cặp đấu', '200 ms', '500 ms', '1000 ms'], cells)
        references = ('EULRING 2016', 'CARBON 2017', 'PELA 2023') if game == 'gomoku' else ('FSF 1350', 'FSF 1800', 'FSF 2050')
        cells = []
        for engine in SHORT:
            values = []
            for ref in references:
                r, = [r for r in rows if (r['source'], r['game'], r['engine'], r['opponent'], int(r['budget_ms'])) == ('external', game, engine, ref, 1000)]
                value = f"{float(r['score_pct']):.1f}"
                if engine == 'Pure NNUE':
                    value = r'\textcolor{blue!70!black}{\textbf{' + value + '}}'
                elif engine == 'PVS Heuristic' and ref == references[0]:
                    value = r'\textbf{' + value + '}'
                values.append(value)
            cells.append([SHORT[engine], *values])
        headers = ['EULRING', 'CARBON', 'PELA'] if game == 'gomoku' else ['1350', '1800', '2050']
        tabular(f'slides_external_{game}', ['Engine', *headers], cells)


def main():
    with (ROOT / 'paper/data/equal_time_statistics.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 108
    for r in rows:
        assert sum(int(r[k]) for k in ('wins', 'draws', 'losses')) == int(r['games'])
    slide_tables(rows)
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
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True, sharey=True, layout='constrained')
    for ax, game, chosen, color in zip(axes, ('gomoku', 'xiangqi'), (7.5, 8.5), ('#0072B2', '#D55E00')):
        points = evaluation_points(ROOT / f'docs/pure_rl_milestones/{game}_pvs_nnue_milestones.csv')
        ax.plot([p[1] for p in points], [p[2] for p in points], 'o-', ms=3, lw=1, color=color)
        selected, = [p for p in points if p[0] == chosen]
        ax.scatter(selected[1], selected[2], s=80, marker='*', color='#CC3311', zorder=3)
        ax.annotate(f'Selected {chosen:g}h: {selected[2]:.1f}%', (selected[1], selected[2]),
                    xytext=(-3, 9), textcoords='offset points', ha='right', fontsize=7)
        ax.set(title=game.title(), ylabel='External score (%)', xlim=(0, 8.7), ylim=(0, 100))
        ax.set_xticks([0, 2, 4, 6, 8.5])
        ax.tick_params(labelsize=7)
        ax.title.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Actual cumulative training time (hours)', fontsize=8)
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'paper/figures/training_evaluation.{ext}', dpi=180)
    plt.close(fig)
    print('Wrote paper/slide tables and matching Pure-RL evaluation curves through milestone 8.5h.')


if __name__ == '__main__':
    main()
