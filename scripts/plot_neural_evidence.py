"""Render reported internal tournament ratings for the paper and slides."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / 'docs/milestones_summary.csv').open() as f:
    rows = list(csv.DictReader(f))
def save(fig, name):
    fig.savefig(root / 'paper/figures' / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7, 2.65), layout='constrained')
for ax, game, title in zip(axes, ['gomoku','xiangqi'], ['Gomoku','Xiangqi']):
    series = [r for r in rows if r['game'] == game]
    assert len(series) == 8
    for key, label, marker in [('pvs_elo','PVS + NNUE','o'),('az_elo','Gumbel + ResNet','s')]:
        ax.plot([float(r['actual_train_hours']) for r in series], [float(r[key]) for r in series], marker=marker, ms=4, label=label)
    ax.set(title=title, xlabel='Training time (hours)', ylim=(900,1900))
    ax.grid(alpha=.2)
axes[0].set_ylabel('Internal Elo')
axes[1].legend(fontsize=8)
save(fig,'milestone_elo')

fig, axes = plt.subplots(1, 2, figsize=(7,2.65),layout='constrained')
for ax,game,title,ab,depths in zip(axes,['tic_tac_toe','gomoku'],['Tic-tac-toe','Gomoku'],[1094,1620.5],[(9,9),(2,4)]):
    end, = [r for r in rows if r['game']==game and r['milestone']=='24h']
    values=[ab,1000,float(end['pvs_elo'])]
    ax.axvline(1000,color='0.65',ls='--')
    ax.scatter(values,[2,1,0],c=['#23618a','#464646','#ac4d13'])
    for y,v in zip([2,1,0],values):
        ax.annotate(f'{v:.1f}',(v,y),xytext=(5,5),textcoords='offset points',fontsize=9)
    ax.set(title=title, xlabel='Internal Elo',ylim=(-.45,2.6),xlim=(940,1900),yticks=[2,1,0],yticklabels=[f'AB d{depths[0]}','UCT 64',f'PVS d{depths[1]}'])
save(fig,'three_engines')

