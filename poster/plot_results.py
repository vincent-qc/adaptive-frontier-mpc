"""Render compact baseline panels for the poster from the latest benchmark."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

poster = Path(__file__).resolve().parent
latest = poster.parent / 'outputs' / 'latest'
methods = [('afmpc', 'AFMPC'), ('e3', r'Neural-E$^3$'), ('psrl', 'MPC-PSRL'), ('td3', 'TD3')]
environments = [('3p', 'MountainCar Three Peaks'), ('pointmaze', 'PointMaze Large'),
                ('optimum_car', 'LocalOptimumCar')]
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14.5, 'axes.labelsize': 13.5,
                     'axes.titleweight': 'semibold', 'axes.titlepad': 12,
                     'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12})
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.subplots_adjust(left=.07, right=.99, bottom=.06, top=.90, wspace=.28, hspace=.26)
format_steps = FuncFormatter(lambda value, _: f'{value / 1000:g}k' if value else '0')
seed_count = None
for column, (environment, title) in enumerate(environments):
    for index, (method, label) in enumerate(methods):
        record = json.loads((latest / environment / f'{method}.json').read_text())
        assert record['max_steps'] == 30000
        seed_count = record['num_seeds'] if seed_count is None else seed_count
        assert record['num_seeds'] == seed_count
        assert record['frozen_steps'] == 5000
        trials = record['trials']
        hits = sorted(min(step for step, reward in trial['reward_events'] if reward > 0)
                      for trial in trials if any(reward > 0 for _, reward in trial['reward_events']))
        percentages = np.arange(len(hits) + 1) * 100 / len(trials)
        axes[0, column].step([0, *hits, 30000], [*percentages, percentages[-1]],
                             where='post', color=f'C{index}', label=label, linewidth=1.7)
        events = sorted(event for trial in trials for event in trial['frozen']['reward_events'])
        steps = [step for step, _ in events]
        rewards = np.r_[0, np.cumsum([reward for _, reward in events])] / len(trials)
        axes[1, column].step([0, *steps, 5000], [*rewards, rewards[-1]],
                             where='post', color=f'C{index}', linewidth=1.7)
    axes[0, column].set(title=title, xlabel='Training steps', xlim=(0, 30000), ylim=(-2.5, 102.5),
                        yticks=[0, 25, 50, 75, 100], xticks=[0, 10000, 20000, 30000])
    axes[1, column].set(xlabel='Frozen steps', xlim=(0, 5000), xticks=[0, 1000, 2000, 3000, 4000, 5000])
    for row in range(2):
        axes[row, column].xaxis.labelpad = 9
        axes[row, column].xaxis.set_major_formatter(format_steps)
        axes[row, column].grid(alpha=.22)
    if column:
        axes[0, column].tick_params(labelleft=False)
axes[0, 0].set_ylabel('Reached reward (%)')
axes[1, 0].set_ylabel('Mean cumulative reward')
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center',
           bbox_to_anchor=(.53, .99), ncol=4, frameon=False, handlelength=2.5,
           columnspacing=2.5)
output = poster / 'figures' / 'results'
for extension in ('png', 'pdf'):
    fig.savefig(output / f'baselines_comparison.{extension}', dpi=220,
                bbox_inches='tight', pad_inches=.04)
plt.close(fig)
