"""Render the 3p, 30k-step ablation comparison from saved trials."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plotter import Plotter

root = Path(__file__).resolve().parent / 'output'
methods = [('afmpc', 'AFMPC'), ('afmpc_no_adaptation', 'No weight learning'),
           ('afmpc_no_frontier', 'No frontier bonus'), ('afmpc_no_residual', 'No residual score'),
           ('afmpc_no_discount', 'No novelty discount')]
training, frozen = {}, {}
seed_count = 30
for filename, label in methods:
    record = json.loads((root / f'{filename}.json').read_text())
    assert record['env'] == '3p' and record['max_steps'] == 30000
    trials = [trial for trial in record['trials'] if trial['seed'] < seed_count]
    assert sorted(t['seed'] for t in trials) == list(range(seed_count))
    assert all(t['steps'] == 30000 and t['frozen']['steps'] == 5000 for t in trials)
    training[label] = trials
    frozen[label] = [t['frozen'] for t in trials]
    print(label, 'mean frozen reward:', np.mean([sum(reward for _, reward in t['reward_events']) for t in frozen[label]]))

plotter = Plotter('3p', root / 'graphs')
plotter.plot_ttfr(training)
plotter.plot_cumulative_rewards(training)
plotter.plot_frozen(frozen)
plotter._plot_cumulative(frozen, '3p ablations: frozen mean cumulative reward',
                         'Frozen environment steps', 'frozen_mean.png')

plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14.5, 'axes.titleweight': 'semibold',
                     'axes.titlepad': 12, 'axes.labelsize': 13.5,
                     'xtick.labelsize': 12, 'ytick.labelsize': 12})
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
fig.subplots_adjust(left=.07, right=.99, bottom=.13, top=.84, wspace=.23)
for label, trials in training.items():
    first_hits = sorted(min(step for step, reward in t['reward_events'] if reward > 0)
                        for t in trials if any(reward > 0 for _, reward in t['reward_events']))
    fractions = np.arange(len(first_hits) + 1) * 100 / len(trials)
    axes[0].step([0, *first_hits, 30000], [*fractions, fractions[-1]], where='post', label=label)
    events = sorted(event for trial in frozen[label] for event in trial['reward_events'])
    steps = [step for step, _ in events]
    values = np.r_[0, np.cumsum([reward for _, reward in events])] / len(trials)
    axes[1].step([0, *steps, 5000], [*values, values[-1]], where='post', label=label)
axes[0].set(title='Time to first reward', xlabel='Training steps',
            ylabel='Reached reward (%)', xlim=(0, 30000), ylim=(-2.5, 102.5),
            yticks=[0, 25, 50, 75, 100], xticks=[0, 10000, 20000, 30000])
axes[1].set(title='Frozen reward', xlabel='Frozen steps',
            ylabel='Mean cumulative reward', xlim=(0, 5000), xticks=[0, 1000, 2000, 3000, 4000, 5000])
for ax in axes:
    ax.grid(alpha=.25)
    ax.xaxis.labelpad = 9
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value / 1000:g}k' if value else '0'))
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3,
           frameon=False, bbox_to_anchor=(.53, .99))
for extension in ('png', 'pdf'):
    fig.savefig(root / f'comparison.{extension}', dpi=220, bbox_inches='tight', pad_inches=.04)
plt.close(fig)
