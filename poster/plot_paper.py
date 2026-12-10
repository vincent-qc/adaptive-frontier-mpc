import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

root = Path(__file__).resolve().parent.parent
output = root / 'poster/figures/results'
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12})
formatter = FuncFormatter(lambda value, _: f'{value / 1000:g}k' if value else '0')

def draw(ax, records, metric):
    for index, (label, record) in enumerate(records):
        trials = [trial for trial in record['trials'] if trial['seed'] < 30]
        assert len(trials) == 30
        if metric == 'ttfr':
            hits = sorted(min(step for step, reward in t['reward_events'] if reward > 0)
                          for t in trials if any(reward > 0 for _, reward in t['reward_events']))
            values = np.arange(len(hits) + 1) * 100 / len(trials)
            x, y = [0, *hits, 30000], [*values, values[-1]]
        else:
            events = sorted(event for t in trials for event in t['frozen']['reward_events'])
            values = np.r_[0, np.cumsum([reward for _, reward in events])] / len(trials)
            x, y = [0, *[step for step, _ in events], 5000], [*values, values[-1]]
        ax.step(x, y, where='post', label=label, color=f'C{index}', linewidth=1.7)
    if metric == 'ttfr':
        ax.set(title='Time to first reward', xlabel='Training steps', ylabel='Reached reward (%)',
               xlim=(0, 30000), ylim=(-2.5, 102.5), yticks=[0, 25, 50, 75, 100],
               xticks=[0, 10000, 20000, 30000])
    else:
        ax.set(title='Frozen reward', xlabel='Frozen steps', ylabel='Mean cumulative reward',
               xlim=(0, 5000), xticks=[0, 1000, 2000, 3000, 4000, 5000])
    ax.xaxis.set_major_formatter(formatter)
    ax.grid(alpha=.22)

methods = [('afmpc', 'AFMPC'), ('e3', r'Neural-E$^3$'), ('psrl', 'MPC-PSRL'), ('td3', 'TD3')]
for env in ('3p', 'pointmaze', 'optimum_car'):
    records = [(label, json.loads((root / 'outputs/latest' / env / f'{name}.json').read_text()))
               for name, label in methods]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    for ax, metric in zip(axes, ('ttfr', 'frozen')):
        draw(ax, records, metric)
        ax.legend(frameon=False, fontsize=10)
    fig.savefig(output / f'paper_{env}.pdf')
    plt.close(fig)

methods = [('afmpc', 'AFMPC'), ('afmpc_no_adaptation', 'No weight learning'),
           ('afmpc_no_frontier', 'No frontier bonus'), ('afmpc_no_residual', 'No residual score'),
           ('afmpc_no_discount', 'No novelty discount')]
records = [(label, json.loads((root / 'ablations/output' / f'{name}.json').read_text()))
           for name, label in methods]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
for ax, metric in zip(axes, ('ttfr', 'frozen')):
    draw(ax, records, metric)
    ax.legend(frameon=False, fontsize=10)
fig.savefig(output / 'paper_ablations.pdf')
plt.close(fig)
