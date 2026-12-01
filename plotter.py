from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class Plotter:
    """Data maps method names to trials with steps and (step, reward) reward_events."""

    def __init__(self, env_name, output_dir=None):
        self.output_dir = (Path(output_dir) if output_dir is not None else
                           Path(__file__).resolve().parent / "outputs" / "latest" / env_name / "graphs")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_ttfr(self, data):
        fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
        budget = max(trial["steps"] for trials in data.values() for trial in trials)
        for method, trials in data.items():
            method_budget = min(trial["steps"] for trial in trials)
            hits = []
            for trial in trials:
                times = [step for step, reward in trial["reward_events"]
                         if reward > 0 and step <= method_budget]
                if times:
                    hits.append(min(times))
            hits.sort()
            fractions = np.arange(len(hits) + 1) / len(trials)
            ax.step([0, *hits, method_budget], [*fractions, fractions[-1]],
                    where="post", label=method)
        ax.set(title="Time to first reward", xlabel="Environment steps",
               ylabel="Fraction reaching first reward", xlim=(0, budget), ylim=(-0.025, 1.025))
        ax.grid(alpha=0.25)
        ax.legend()
        path = self.output_dir / "ttfr.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return path

    def plot_cumulative_rewards(self, data):
        return self._plot_cumulative(data, "Cumulative reward", "Environment steps", "cumulative.png")

    def plot_frozen(self, data):
        return self._plot_cumulative(data, "Frozen cumulative reward",
                                     "Frozen environment steps", "frozen.png")

    def _plot_cumulative(self, data, title, xlabel, filename):
        fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
        budget = max(trial["steps"] for trials in data.values() for trial in trials)
        for method, trials in data.items():
            method_budget = min(trial["steps"] for trial in trials)
            events = sorted(event for trial in trials for event in trial["reward_events"]
                            if event[0] <= method_budget)
            steps = [step for step, _ in events]
            values = np.r_[0, np.cumsum([reward for _, reward in events])] / len(trials)
            ax.step([0, *steps, method_budget], [*values, values[-1]],
                            where="post", label=method)
        ax.set(title=title, xlabel=xlabel,
               ylabel="Mean cumulative reward", xlim=(0, budget))
        ax.grid(alpha=0.25)
        ax.legend()
        path = self.output_dir / filename
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return path
