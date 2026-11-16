import argparse
import random
from pathlib import Path

import matplotlib
import numpy as np
import torch
from bsuite.environments.deep_sea import DeepSea
from matplotlib.lines import Line2D

from agent import Agent
from dqn_baseline import DQNBaseline
from scorer import Scorer

matplotlib.use("Agg")
import matplotlib.pyplot as plt


AGENTS = (("Model-based exploration", True), ("Epsilon-greedy DQN", False))
SEED_COUNT = 5


def greedy_goal_rate(agent, env, episodes):
    initial_hits = env.bsuite_info()["denoised_return"]
    for _ in range(episodes):
        step = env.reset()
        while not step.last():
            state = torch.as_tensor(step.observation, dtype=torch.float32).flatten()
            step = env.step(agent.act(state, explore=False))
    return (env.bsuite_info()["denoised_return"] - initial_hits) / episodes


def run(args, model_based, seed, size=None):
    random.seed(seed)
    torch.manual_seed(seed)
    sweep = size is not None
    env = DeepSea(
        size=size if sweep else args.size,
        deterministic=not args.stochastic,
        seed=seed,
        mapping_seed=seed,
    )
    agent = Agent(env, args.depth, Scorer()) if model_based else DQNBaseline(env)
    if args.greedy_goal:
        eval_env = DeepSea(
            size=args.size, deterministic=not args.stochastic,
            seed=(seed + 1) % 2**32, mapping_seed=seed,
        )
    returns = []
    for episode in range(1, args.episodes + 1):
        if model_based:
            episode_return = agent.train(args.d_iters, args.p_iters)
        else:
            progress = (episode - 1) / max(1, args.episodes - 1)
            epsilon = args.epsilon_start + progress * (args.epsilon_end - args.epsilon_start)
            episode_return = agent.train_episode(args.p_iters, epsilon=epsilon)
        if sweep:
            if 10 * env.bsuite_info()["total_bad_episodes"] < 9 * episode:
                return episode
        elif args.greedy_goal:
            if episode % args.eval_interval == 0 or episode == args.episodes:
                returns.append(greedy_goal_rate(agent, eval_env, args.eval_episodes))
        elif args.first_goal:
            returns.append(int(env.bsuite_info()["denoised_return"] > 0))
        else:
            returns.append(episode_return)
    if sweep:
        return None
    return returns


def plot_returns(results, title, output, window=25, first_goal=False, eval_at=None):
    fig, ax = plt.subplots(figsize=(9, 5))
    window = 1 if first_goal or eval_at is not None else window
    for label, runs in results.items():
        returns = np.asarray(runs)
        episodes = np.arange(1, returns.shape[1] + 1)
        starts = np.maximum(episodes - window, 0)
        totals = np.pad(returns.cumsum(axis=1), ((0, 0), (1, 0)))
        rolling = (totals[:, episodes] - totals[:, starts]) / (episodes - starts)
        x_values = episodes if eval_at is None else eval_at
        line, = ax.plot(
            x_values, rolling.mean(axis=0), label=label,
            drawstyle="steps-post" if first_goal else "default",
        )
        ax.fill_between(
            x_values, rolling.min(axis=0), rolling.max(axis=0),
            color=line.get_color(), alpha=0.16, step="post" if first_goal else None,
        )

    ax.set_title(title)
    ax.set_xlabel("Training episode")
    if first_goal:
        ax.set_ylabel("Fraction of runs that reached the goal")
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks(np.linspace(0, 1, 6))
    elif eval_at is not None:
        ax.set_ylabel("Greedy goal-hit rate")
        ax.set_ylim(-0.03, 1.03)
    else:
        ax.set_ylabel(f"Mean return (last {window} episodes)" if window > 1 else "Episode return")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", title="Mean and min–max across 5 runs")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_scaling(results, sizes, budget, title, output):
    fig, ax = plt.subplots(figsize=(9, 5.3))
    handles = []
    offsets = np.linspace(-0.12, 0.12, SEED_COUNT)
    separation = min(np.diff(sizes)) if len(sizes) > 1 else 1
    for (label, runs), color, shift in zip(results.items(), ("C0", "C1"), (-0.2, 0.2)):
        handles.append(Line2D([], [], color=color, linewidth=3, label=label))
        for size, times in zip(sizes, runs):
            x_values = size + separation * (shift + offsets)
            solved = np.array([time is not None for time in times])
            episodes = [time for time in times if time is not None]
            ax.scatter(x_values[solved], episodes, color=color, zorder=3)
            ax.scatter(x_values[~solved], [budget] * (SEED_COUNT - len(episodes)),
                       color=color, marker="x", zorder=3)

    reference_sizes = np.linspace(sizes[0] - 0.4, sizes[-1] + 0.4, 100)
    reference, = ax.plot(reference_sizes, np.exp2(reference_sizes), "--", color="0.4",
                         label=r"bsuite dithering reference ($2^N$)")
    ax.axhline(budget, color="0.75", linewidth=1)
    handles.extend((reference, Line2D([], [], marker="x", linestyle="none", color="0.35",
                                      label=f"Threshold not reached by {budget:,} episodes")))
    ax.set_yscale("log")
    ax.set_ylim(0.8, budget * 1.6)
    ax.set_xticks(sizes)
    ax.set_xlabel("Grid size (N × N)")
    ax.set_ylabel("Episodes until fewer than 90% bad episodes")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_scaling_summary(results, sizes, budget, title, output):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, runs in results.items():
        capped_means = [np.mean([budget if time is None else time for time in times]) for times in runs]
        ax.plot(sizes, capped_means, marker="o", linewidth=2, label=label)

    ax.set_title(title)
    ax.set_xlabel("Grid size (N × N)")
    ax.set_ylabel(f"Mean episodes to threshold (cap: {budget:,})")
    ax.set_xticks(sizes)
    ax.set_ylim(0, budget * 1.07)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare model-based exploration with DQN on DeepSea.")
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--window", type=int, default=25, help="Trailing window per seed; use 1 for raw returns")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first-goal", action="store_true", help="Plot whether each seed has reached the goal yet")
    mode.add_argument("--greedy-goal", action="store_true", help="Plot periodic greedy goal-hit rates")
    mode.add_argument("--sweep-sizes", type=int, nargs="+", metavar="N", help="Plot episodes to the bsuite threshold by grid size")
    parser.add_argument("--scaling-summary", action="store_true", help="Show the capped mean instead of individual sweep runs")
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="First of five consecutive seeds")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--d-iters", type=int, default=10)
    parser.add_argument("--p-iters", type=int, default=10)
    parser.add_argument("--epsilon-start", type=float, default=0.5, help="DQN starting epsilon")
    parser.add_argument("--epsilon-end", type=float, default=0.05, help="DQN final epsilon")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.size, args.episodes, args.depth, args.window) < 1:
        parser.error("size, episodes, depth, and window must be positive")
    if min(args.d_iters, args.p_iters) < 0:
        parser.error("update counts must be nonnegative")
    if not (0 <= args.epsilon_start <= 1 and 0 <= args.epsilon_end <= 1):
        parser.error("exploration probabilities must be between 0 and 1")
    if args.greedy_goal and min(args.eval_interval, args.eval_episodes) < 1:
        parser.error("eval interval and eval episodes must be positive")
    if args.sweep_sizes and min(args.sweep_sizes) < 1:
        parser.error("sweep sizes must be positive")
    if args.scaling_summary and not args.sweep_sizes:
        parser.error("--scaling-summary requires --sweep-sizes")

    variant = "Stochastic DeepSea" if args.stochastic else "DeepSea"
    if args.sweep_sizes:
        sizes = sorted(set(args.sweep_sizes))
        results = {label: [] for label, _ in AGENTS}
        for size in sizes:
            for label, model_based in AGENTS:
                times = [run(args, model_based, seed, size) for seed in range(args.seed, args.seed + SEED_COUNT)]
                results[label].append(times)
                print(f"{size}×{size} {label}: {times} (None = budget reached)", flush=True)
        plot = plot_scaling_summary if args.scaling_summary else plot_scaling
        suffix = "scaling_summary" if args.scaling_summary else "scaling"
        output = args.output or Path(f"runs/deepsea_{suffix}.png")
        plot(results, sizes, args.episodes, f"{variant} exploration scaling", output)
        print(f"Saved {output}")
        return

    results = {}
    for label, model_based in AGENTS:
        results[label] = []
        for seed in range(args.seed, args.seed + SEED_COUNT):
            print(f"Training {label} (seed {seed})...", flush=True)
            results[label].append(run(args, model_based, seed))

    metric = "first_goal" if args.first_goal else "returns"
    eval_at = None
    if args.greedy_goal:
        metric = "greedy_goal"
        eval_at = [*range(args.eval_interval, args.episodes, args.eval_interval), args.episodes]
    output = args.output or Path(f"runs/deepsea_{metric}.png")
    plot_returns(results, f"{variant} ({args.size} × {args.size})", output, args.window, args.first_goal, eval_at)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
