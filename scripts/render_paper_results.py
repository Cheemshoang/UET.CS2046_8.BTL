"""Generate paper figures and table rows from verified experiment summaries."""

import gzip
import json
import random
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


NAMES = {'standard': 'Standard', 'no_sqrt': 'No square root', 'no_log': 'No logarithm',
         'ucb1_tuned': 'Variance proxy', 'progressive_bias': 'Progressive bias'}
GAMES = {'tic_tac_toe': 'Tic-tac-toe', 'gomoku': 'Gomoku', 'xiangqi': 'Xiangqi'}
ROOT = Path(__file__).resolve().parents[1] / 'paper'


def load(name):
    path = ROOT / 'data' / 'experiments' / name / 'summary.json'
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    if any(c['games'] < 50 or c['technical_games'] for c in data['cohorts']):
        raise ValueError('Only complete error-free cohorts belong in these figures')
    return data


def score_interval(stats):
    rng = random.Random(4242)
    populations = [[1.0] * side['wins'] + [0.5] * side['draws'] + [0.0] * side['losses']
                   for side in stats['by_side'].values()]
    count = sum(map(len, populations))
    samples = [sum(sum(rng.choices(p, k=len(p))) for p in populations if p) / count
               for _ in range(2000)]
    quantiles = statistics.quantiles(samples, n=40, method='inclusive')
    return quantiles[0], quantiles[-1]


def save(fig, name):
    for suffix in ('pdf', 'png'):
        fig.savefig(ROOT / 'figures' / f'{name}.{suffix}', dpi=300)
    plt.close(fig)


def write_table(name, columns, header, rows):
    lines = [r'\begin{tabular}{@{}' + columns + '@{}}', r'\toprule',
             header + r' \\', r'\midrule', *rows, r'\bottomrule', r'\end{tabular}']
    (ROOT / 'tables' / f'{name}.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def tuning(name, suffix, legend_location='upper left', win_only=False):
    data = load(name)
    if data is None:
        return
    metrics = ('win_rate',) if win_only else ('win_rate', 'score_rate')
    height = 1.9 if win_only else 2.9
    fig, axes = plt.subplots(len(metrics), 1, figsize=(3.5, height), sharex=True,
                             squeeze=False, layout='constrained')
    axes = axes[:, 0]
    for c, marker, style in zip((0.5, 1.0, 1.4, 2.0), ('o', 's', '^', 'D'), ('-', '--', '-.', ':')):
        cohorts = sorted([co for co in data['cohorts'] if co['config']['players'][1]['params']['c'] == c],
                         key=lambda co: co['config']['players'][1]['budget']['iterations'])
        xs = [co['config']['players'][1]['budget']['iterations'] for co in cohorts]
        for ax, metric in zip(axes, metrics):
            ax.plot(xs, [100 * co['players'][1][metric] for co in cohorts],
                    marker=marker, linestyle=style, markersize=3, linewidth=1, label=f'c={c:g}')
    for ax, metric in zip(axes, metrics):
        ax.set_ylabel('Win rate (%)' if metric == 'win_rate' else 'Score rate (%)')
    axes[-1].set_xlabel('MCTS iterations per move')
    for ax in axes:
        ax.set_ylim(-3, 103)
        ax.set_xscale('log')
        ax.set_xticks([100, 1000, 5000], ['100', '1000', '5000'])
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, ncol=2, loc=legend_location)
    save(fig, f'tuning_{suffix}')


def main():
    assert score_interval({'by_side': {s: {'wins': 0, 'draws': 25, 'losses': 0}
                                       for s in ('first', 'second')}}) == (0.5, 0.5)
    (ROOT / 'figures').mkdir(parents=True, exist_ok=True)
    tables = ROOT / 'tables';tables.mkdir(parents=True, exist_ok=True)
    manifest = []
    for path in sorted((ROOT / 'data' / 'experiments').glob('*/summary.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        manifest.append({'dataset': data['dataset'], 'summary': path.relative_to(ROOT.parent).as_posix(),
                         'source_run': data['source_run'], 'source_commit': data['source_commit'],
                         'games': sum(c['games'] for c in data['cohorts']), 'cohorts': len(data['cohorts']),
                         'technical_games': sum(c['technical_games'] for c in data['cohorts']),
                         'wall_seconds': data['wall_seconds'], 'raw_sha256': data['raw_sha256']})
    (ROOT / 'data' / 'experiment_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    tuning('e2_ttt', 'ttt')
    tuning('e3_gomoku', 'gomoku')
    variants = [('ttt', 'Primary', load('e4_ttt')), ('gomoku', 'Primary', load('e5_gomoku')),
                ('gomoku', 'Sensitivity', load('e5s_gomoku'))]
    present = list(dict.fromkeys(s for s, _, data in variants if data is not None))
    fig, axes = plt.subplots(1, len(present), figsize=(3.5 * len(present), 2.5),
                             squeeze=False, layout='constrained')
    rows = []
    for suffix, stage, data in variants:
        game = 'tic_tac_toe' if suffix == 'ttt' else 'gomoku'
        if data is None:
            continue
        labels, values, errors_low, errors_high = [], [], [], []
        for co in data['cohorts']:
            stats = co['players'][1];variant = stats['player']['params']['uct_variant']
            iterations = stats['player']['budget']['iterations']
            rows.append(f"{GAMES[game]} & {iterations} & {NAMES[variant]} & {stats['wins']} & {stats['draws']} & {stats['losses']} & "
                        f"{100*stats['win_rate']:.1f} & {100*stats['score_rate']:.1f} & {stats['mean_think_ms']:.2f} \\\\")
            low, high = score_interval(stats)
            labels.append(NAMES[variant]);values.append(100 * stats['score_rate'])
            errors_low.append(max(0, 100 * (stats['score_rate'] - low)))
            errors_high.append(max(0, 100 * (high - stats['score_rate'])))
        ax = axes[0][present.index(suffix)]
        grouped = suffix == 'gomoku' and load('e5s_gomoku') is not None
        offset = (-0.19 if stage == 'Primary' else 0.19) if grouped else 0
        bars = ax.bar([i + offset for i in range(len(values))], values,
                      width=0.35 if grouped else 0.7,
                      color='#0072B2' if stage == 'Primary' else '#D55E00',
                      label=f'{stage}: {iterations:,} iterations',
                      yerr=[errors_low, errors_high], capsize=2)
        ax.bar_label(bars, labels=[f'{value:g}' for value in values], padding=3, fontsize=7)
        ax.scatter([i + offset for i, value in enumerate(values) if value == 0],
                   [0 for value in values if value == 0], s=10, zorder=3,
                   color='#0072B2' if stage == 'Primary' else '#D55E00')
        ax.set_xticks(range(len(values)), labels, rotation=30, ha='right', fontsize=7)
        ax.set_ylim(0, 105);ax.set_ylabel('Score vs alpha-beta (%)')
        ax.set_title(GAMES[game]);ax.grid(axis='y', alpha=0.2);ax.set_axisbelow(True)
        ax.legend(fontsize=7, loc='upper right')
    write_table('variants_rows', 'lrlrrrrrr',
                r'Game & Iter. & Tree policy & W & D & L & Win (\%) & Score (\%) & ms/move', rows)
    save(fig, 'uct_variants')

    rows, rollout_data = [], []
    for game, name in (('tic_tac_toe', 'e6_ttt'), ('gomoku', 'e6_gomoku'), ('xiangqi', 'e8_xiangqi')):
        data = load(name)
        if data is None:
            rows.append(f"{GAMES[game]} & \\multicolumn{{5}}{{c}}{{Deferred}} \\\\");continue
        random_stats, heuristic = data['cohorts'][0]['players']
        assert [s['player']['params']['rollout_policy']
                for s in (random_stats, heuristic)] == ['random', 'heuristic']
        assert random_stats['player']['budget'] == heuristic['player']['budget']
        rows.append(f"{GAMES[game]} & {heuristic['wins']} & {heuristic['draws']} & {heuristic['losses']} & "
                    f"{random_stats['mean_think_ms']:.2f} & {heuristic['mean_think_ms']:.2f} \\\\")
        rollout_data.append((game, random_stats, heuristic))
    write_table('rollout_rows', 'lrrrrr', r'Game & $n_w^h$ & $n_d$ & $n_l^h$ & $t_r$ & $t_h$', rows)
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.9), layout='constrained')
    for i, (game, random_stats, heuristic) in enumerate(rollout_data):
        for offset, stats, label, color in ((-0.18, random_stats, 'Random', '#0072B2'),
                                           (0.18, heuristic, 'Heuristic', '#D55E00')):
            axes[0].bar(i + offset, 100 * stats['score_rate'], width=0.32, color=color,
                        label=label if i == 0 else None)
            axes[1].bar(i + offset, stats['mean_think_ms'], width=0.32, color=color)
    axes[0].set_ylabel('Direct-play score (%)');axes[0].set_ylim(0, 105);axes[0].legend(fontsize=7)
    axes[1].set_ylabel('Mean thinking time (ms)');axes[1].set_yscale('log')
    axes[1].set_ylim(1, max(s['mean_think_ms'] for _, r, h in rollout_data for s in (r, h)) * 1.8)
    axes[1].yaxis.set_minor_formatter(NullFormatter())
    for ax in axes:
        ax.set_xticks(range(len(rollout_data)), [GAMES[g] for g, _, _ in rollout_data])
        ax.grid(axis='y', alpha=0.2);ax.set_axisbelow(True)
    save(fig, 'rollout_comparison')

    rows, fixed_data = [], []
    for suffix, game in (('ttt', 'tic_tac_toe'), ('gomoku', 'gomoku')):
        data = load(f'e12_{suffix}')
        if data is None:
            continue
        cohorts = data['cohorts']
        assert len(cohorts) == 2
        assert {c['config']['players'][1]['params']['rollout_policy']
                for c in cohorts} == {'random', 'heuristic'}
        assert cohorts[0]['config']['players'][0] == cohorts[1]['config']['players'][0]
        assert cohorts[0]['config']['players'][1]['budget'] == cohorts[1]['config']['players'][1]['budget']
        assert cohorts[0]['config']['seed'] == cohorts[1]['config']['seed'] == 60042
        shared_params = [{k: v for k, v in c['config']['players'][1]['params'].items()
                          if k != 'rollout_policy'} for c in cohorts]
        assert shared_params[0] == shared_params[1]
        stats = {c['players'][1]['player']['params']['rollout_policy']: c['players'][1]
                 for c in cohorts}
        fixed_data.append((game, stats))
        for policy in ('random', 'heuristic'):
            s = stats[policy]
            rows.append(f"{'TTT' if suffix == 'ttt' else 'Gomoku'} & {policy.title()} & "
                        f"{s['wins']} & {s['draws']} & {s['losses']} & "
                        f"{100*s['score_rate']:.1f} & {s['mean_think_ms']:.2f}" + r" \\")
    xi_ab = load('e7_xiangqi')
    if xi_ab is not None:
        assert len(xi_ab['cohorts']) == 1
        cohort = xi_ab['cohorts'][0]
        ab, mc = cohort['players']
        assert ab['player']['strategy'].endswith(':MinimaxAgent')
        assert ab['player']['params']['alpha_beta'] and ab['player']['budget']['depth'] == 3
        assert mc['player']['strategy'].endswith(':MCTSAgent')
        assert mc['player']['params']['rollout_policy'] == 'heuristic'
        assert mc['player']['budget']['iterations'] == 64
        assert mc['player']['params']['max_rollout_steps'] == 8
        assert mc['player']['params']['uct_variant'] == 'standard'
        rows.append(f"Xiangqi & Heuristic & {mc['wins']} & {mc['draws']} & {mc['losses']} & "
                    f"{100*mc['score_rate']:.1f} & {mc['mean_think_ms']:.2f}" + r" \\")
        fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.9), layout='constrained')
        values = [mc[k] for k in ('wins', 'draws', 'losses')]
        assert sum(values) == 50
        bars = axes[0].bar(range(3), values, color=['#0072B2', '#999999', '#D55E00'])
        axes[0].bar_label(bars, padding=3, fontsize=7)
        axes[0].set_xticks(range(3), ['MCTS wins', 'Draws', 'MCTS losses'])
        axes[0].set_ylim(0, 60);axes[0].set_ylabel('Matches')
        axes[0].set_title('Xiangqi: 50 matches, MCTS c=1.4', fontsize=8)
        times = [ab['mean_think_ms'], mc['mean_think_ms']]
        bars = axes[1].bar(range(2), times, color=['#555555', '#D55E00'])
        axes[1].bar_label(bars, labels=[f'{t:,.1f}' for t in times], padding=3, fontsize=7)
        axes[1].set_xticks(range(2), ['Alpha-beta d3', 'Heuristic MCTS 64/8'])
        axes[1].set_yscale('log');axes[1].set_ylim(1, max(times)*6)
        axes[1].set_ylabel('Mean thinking time (ms)')
        for ax in axes:
            ax.grid(axis='y', alpha=0.2);ax.set_axisbelow(True)
        save(fig, 'xiangqi_vs_ab')
    if fixed_data:
        write_table('heuristic_ab_rows', 'llrrrrr',
                    r'Game & Rollout & W & D & L & SR (\%) & ms/move', rows)
        fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.9), layout='constrained')
        for i, (game, stats) in enumerate(fixed_data):
            for offset, policy, color in ((-0.18, 'random', '#0072B2'),
                                           (0.18, 'heuristic', '#D55E00')):
                s = stats[policy]
                low, high = score_interval(s)
                bars = axes[0].bar(i + offset, 100*s['score_rate'], width=0.32, color=color,
                            label=policy.title() if i == 0 else None,
                            yerr=[[max(0, 100*(s['score_rate']-low))],
                                  [max(0, 100*(high-s['score_rate']))]], capsize=2)
                axes[0].bar_label(bars, labels=[f"{100*s['score_rate']:g}"], padding=3, fontsize=7)
                axes[1].bar(i + offset, s['mean_think_ms'], width=0.32, color=color)
        axes[0].set_ylabel('Score vs alpha-beta (%)')
        axes[0].set_ylim(0, 105);axes[0].legend(fontsize=7)
        axes[1].set_ylabel('MCTS thinking time (ms)');axes[1].set_yscale('log')
        axes[1].set_ylim(1, max(s['mean_think_ms'] for _, p in fixed_data for s in p.values())*1.8)
        axes[1].yaxis.set_minor_formatter(NullFormatter())
        for ax in axes:
            ax.set_xticks(range(len(fixed_data)), [GAMES[g] for g, _ in fixed_data])
            ax.grid(axis='y', alpha=0.2);ax.set_axisbelow(True)
        save(fig, 'heuristic_vs_ab')

    costs = json.loads((ROOT / 'data' / 'search_cost_summary.json').read_text(encoding='utf-8'))
    rows = [f"{GAMES[c['game']]} & {'Alpha-beta' if c['alpha_beta'] else 'Minimax'} & "
            f"{c['mean_nodes']:.1f} & {c['mean_cutoffs']:.1f} & {c['mean_median_ms']:.2f}" + r" \\"
            for c in costs]
    write_table('search_rows', 'llrrr', 'Game & Search & Nodes & Cutoffs & Time (ms)', rows)

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.0), layout='constrained')
    for offset, enabled, label, color in ((-0.18, False, 'Minimax', '#0072B2'),
                                         (0.18, True, 'Alpha-beta', '#D55E00')):
        selected = [next(c for c in costs if c['game'] == game and c['alpha_beta'] == enabled)
                    for game in ('tic_tac_toe', 'gomoku')]
        assert [c['positions'] for c in selected] == [6, 11]
        for ax, metric in zip(axes, ('mean_nodes', 'mean_median_ms')):
            values = [c[metric] for c in selected]
            bars = ax.bar([offset, 1+offset], values, width=0.32, color=color, label=label)
            ax.bar_label(bars, labels=[f'{v:,.1f}' for v in values], fontsize=7, padding=3)
    axes[0].set_ylabel('Mean node visits');axes[0].legend(fontsize=7, ncol=2)
    axes[1].set_ylabel('Mean of median time (ms)')
    for ax, metric in zip(axes, ('mean_nodes', 'mean_median_ms')):
        ax.set_yscale('log');ax.set_ylim(1, max(c[metric] for c in costs)*12)
        ax.set_xticks([0, 1], ['Tic-tac-toe', 'Gomoku'])
        ax.grid(axis='y', alpha=0.2);ax.set_axisbelow(True)
    save(fig, 'search_efficiency')

    xi_path = ROOT / 'data' / 'xiangqi_cost' / 'summary.json'
    if xi_path.exists():
        xi = json.loads(xi_path.read_text())['models']
        assert len(xi) == 4 and all(c['positions'] == c['repeats'] == 3 for c in xi)
        assert [c['model'] for c in xi] == ['alpha_beta_d3', 'random_i64_r8',
                                           'heuristic_i64_r8', 'heuristic_i30_r60']
        values = [c['mean_median_ms']/1000 for c in xi]
        lower = [(c['mean_median_ms']-c['min_position_median_ms'])/1000 for c in xi]
        upper = [(c['max_position_median_ms']-c['mean_median_ms'])/1000 for c in xi]
        fig, ax = plt.subplots(figsize=(3.5, 2.6), layout='constrained')
        bars = ax.bar(range(4), values, color=['#555555', '#0072B2', '#D55E00', '#CC79A7'],
                      yerr=[lower, upper], capsize=3)
        ax.bar_label(bars, labels=[f'{v:.2f}' for v in values], fontsize=7, padding=3)
        ax.set_xticks(range(4), ['AB d3', 'Random 64/8', 'Heur. 64/8', 'Heur. 30/60'],
                      rotation=25, ha='right', fontsize=7)
        ax.set_yscale('log');ax.set_ylim(0.03, max(values)*2.5)
        ax.set_ylabel('Decision time (s)')
        ax.set_xlabel('MCTS labels: iterations / rollout cutoff', fontsize=7)
        ax.set_title('3 opening positions; medians of 3 repeats\nWhiskers: range across positions', fontsize=8)
        ax.grid(axis='y', alpha=0.2);ax.set_axisbelow(True)
        save(fig, 'xiangqi_opening_cost')

    data = load('e4_ttt')
    with gzip.open(ROOT / 'data' / 'experiments' / 'e4_ttt' / 'games.jsonl.gz', 'rt', encoding='utf-8') as raw:
        match = json.loads(next(raw))
    from src.games.connect_n import ConnectN
    game = ConnectN();state = game.initial_state()
    for ply, turn in enumerate(match['moves']):
        player = match['players'][0 if turn['player'] == 1 else 1]
        if player['strategy'].endswith(':MCTSAgent'):
            break
        state = game.apply_move(state, turn['move'])
    root = {'seed': match['seed'], 'ply': ply, 'board': list(state.board),
            'side': turn['player'], 'move': turn['move'], 'metrics': turn['metrics']}
    assert sum(c['visits'] for c in turn['metrics']['candidates']) == turn['metrics']['iterations']
    rows = []
    for candidate in turn['metrics']['candidates']:
        move = '(' + ','.join(map(str, candidate['move'])) + ')'
        cells = [f'${move}$', f"{candidate['wins']:.1f}", str(candidate['visits']),
                 f"{candidate['score']:.4f}", f"{candidate['uct']:.4f}"]
        if candidate['move'] == turn['move']:
            cells = ['\\textbf{' + cell + '}' for cell in cells]
        rows.append(' & '.join(cells) + ' \\\\')
    write_table('root_rows', 'lrrrr', r'Move & $W_i$ & $N_i$ & $W_i/N_i$ & UCT', rows)
    (ROOT / 'data' / 'e11_root_example.json').write_text(json.dumps(root, indent=2) + '\n', encoding='utf-8')
    fig, ax = plt.subplots(figsize=(1.8, 1.8), layout='constrained')
    for boundary in (0.5, 1.5):
        ax.axhline(boundary, color='0.4', linewidth=0.8)
        ax.axvline(boundary, color='0.4', linewidth=0.8)
    for index, piece in enumerate(state.board):
        if piece:
            ax.text(index % 3, index // 3, 'X' if piece == 1 else 'O',
                    ha='center', va='center', fontsize=18)
    r, c = turn['move']
    ax.plot(c, r, marker='s', markersize=22, markerfacecolor='none',
            markeredgecolor='#0072B2', markeredgewidth=1.3)
    ax.set(xlim=(-0.5, 2.5), ylim=(2.5, -0.5), aspect='equal',
           xticks=[0, 1, 2], yticks=[0, 1, 2], xlabel='Column', ylabel='Row')
    ax.set_title(f"Seed {root['seed']}, ply {root['ply']}", fontsize=8)
    save(fig, 'e11_root_board')
    print('Generated figures and table rows from completed datasets only.')


if __name__ == '__main__':
    main()
