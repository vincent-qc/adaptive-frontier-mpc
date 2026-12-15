import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from experiments.psrl import MPCPSRL
from experiments.e3 import NeuralE3
from experiments.td3 import TD3
from plotter import Plotter
from runners.mountaincar import MountainCarRunner
from runners.optimum_car import OptimumCarRunner
from runners.mountaincar_3p import MountainCar3PeakRunner
from runners.pointmaze import PointMazeRunner
from src.learner_agent import LearnerAgent


# Supported methods and their default constructor parameters.
AGENTS = [
    {"name": "AFMPC", "label": "AFMPC", "factory": LearnerAgent, "params": {}},
    {"name": "MPC-PSRL", "label": "PSRL", "factory": MPCPSRL, "params": {}},
    {"name": "Neural-E3", "label": "E3", "factory": NeuralE3, "params": {}},
    {"name": "TD3", "label": "TD3", "factory": TD3, "params": {}},
]

OUTPUTS = Path(__file__).resolve().parent / "outputs"
ENVIRONMENTS = {
    "pointmaze": PointMazeRunner,
    "3p": MountainCar3PeakRunner,
    "mc": MountainCarRunner,
    "optimum_car": OptimumCarRunner,
}


def summarize_trials(trials):
    per_seed = []
    for seed, trial in enumerate(trials):
        events = trial["reward_events"]
        hits = [step for step, reward in events if reward > 0]
        rewards = [reward for _, reward in events]
        if len(events) < trial["steps"]:
            rewards.append(0.0)
        row = {
            "seed": trial.get("seed", seed),
            "steps": trial["steps"],
            "elapsed_seconds": trial["elapsed_seconds"],
            "steps_per_second": trial["steps"] / trial["elapsed_seconds"],
            "cumulative_reward": float(sum(rewards)),
            "max_step_reward": float(max(rewards)),
            "first_reward_step": min(hits) if hits else None,
            "positive_reward_events": len(hits),
        }
        if "map" in trial:
            row["map"] = trial["map"]
        per_seed.append(row)
    first_rewards = [row["first_reward_step"] for row in per_seed if row["first_reward_step"] is not None]
    returns = [row["cumulative_reward"] for row in per_seed]
    return {
        "total_steps": sum(row["steps"] for row in per_seed),
        "avg_steps_per_second": float(np.mean([row["steps_per_second"] for row in per_seed])),
        "avg_elapsed_seconds": float(np.mean([row["elapsed_seconds"] for row in per_seed])),
        "avg_cumulative_reward": float(np.mean(returns)),
        "std_cumulative_reward": float(np.std(returns)),
        "max_cumulative_reward": max(returns),
        "max_step_reward": max(row["max_step_reward"] for row in per_seed),
        "reward_discovery_rate": len(first_rewards) / len(per_seed),
        "avg_time_to_first_reward_steps": float(np.mean(first_rewards)) if first_rewards else None,
        "median_time_to_first_reward_steps": float(np.median(first_rewards)) if first_rewards else None,
        "avg_capped_time_to_first_reward_steps": float(np.mean([
            row["first_reward_step"] if row["first_reward_step"] is not None else row["steps"]
            for row in per_seed])),
        "avg_positive_reward_events": float(np.mean([row["positive_reward_events"] for row in per_seed])),
        "per_seed": per_seed,
    }


def append_trials(original, addition):
    """Combine disjoint seeds from matching experiments without changing either input."""
    for key in ('agent', 'method', 'env', 'max_steps', 'frozen_steps', 'params'):
        if original[key] != addition[key]:
            raise ValueError(f"Cannot append experiments with different {key}.")
    trials = original['trials'] + addition['trials']
    seeds = [trial['seed'] for trial in trials]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Cannot append duplicate seeds.")
    for record in (original, addition):
        if len(record['trials']) != record['num_seeds']:
            raise ValueError("Trial count does not match num_seeds.")
        if any(trial['steps'] != record['max_steps'] or
               (record['frozen_steps'] and trial['frozen']['steps'] != record['frozen_steps'])
               for trial in record['trials']):
            raise ValueError("Cannot append incomplete trials.")
    trials = sorted(trials, key=lambda trial: trial['seed'])
    batches = []
    for record in (original, addition):
        batches.extend(record.get('seed_batches', [{
            'seeds': [trial['seed'] for trial in record['trials']],
            'created_at': record['created_at'],
        }]))
    stats = {'training': summarize_trials(trials)}
    if original['frozen_steps']:
        stats['frozen'] = summarize_trials([trial['frozen'] for trial in trials])
    return {**original, 'created_at': addition['created_at'], 'num_seeds': len(trials),
            'seed_start': min(seeds), 'seed_batches': batches, 'trials': trials, 'stats': stats}


def run(agent_names, env_name, max_steps=30000, num_seeds=10, threads=32, frozen_steps=5000,
        agent_params=None, output_dir=None, seed_start=0):
    if max_steps <= 0 or num_seeds <= 0 or threads <= 0:
        raise ValueError("max_steps, num_seeds, and threads must be positive.")
    if frozen_steps < 0:
        raise ValueError("frozen_steps must be nonnegative.")
    if not isinstance(seed_start, int) or seed_start < 0:
        raise ValueError("seed_start must be a nonnegative integer.")
    available = {spec["label"].lower(): spec for spec in AGENTS}
    names = list(dict.fromkeys(name.lower() for name in agent_names))
    if not names or any(name not in available for name in names):
        raise ValueError(f"Choose agents from: {', '.join(available)}")
    agent_params = {} if agent_params is None else agent_params
    if (not isinstance(agent_params, dict)
            or any(name not in names or not isinstance(params, dict)
                   for name, params in agent_params.items())):
        raise ValueError("agent_params must map selected agent names to parameter objects.")
    selected = [dict(available[name], params={**available[name]["params"],
                                            **agent_params.get(name, {})}) for name in names]
    if env_name not in ENVIRONMENTS:
        raise ValueError(f"Unknown environment: {env_name}")
    runner_class = ENVIRONMENTS[env_name]

    now = datetime.now(ZoneInfo("America/New_York"))
    archive_dir = OUTPUTS / f"{now.strftime('%m_%d_%H_%M')}_{env_name}"
    latest_dir = Path(output_dir) if output_dir is not None else OUTPUTS / "latest" / env_name
    archive_dir.mkdir(parents=True, exist_ok=True)
    latest_dir.mkdir(parents=True, exist_ok=True)

    def save_result(result):
        spec = next(spec for spec in selected if spec["name"] == result["method"])
        trials = result["trials"]
        stats = {"training": summarize_trials(trials)}
        if frozen_steps > 0:
            stats["frozen"] = summarize_trials([trial["frozen"] for trial in trials])
        payload = {
            "agent": spec["label"].lower(),
            "method": spec["name"],
            "env": env_name,
            "created_at": now.isoformat(),
            "params": spec["params"],
            "max_steps": max_steps,
            "num_seeds": num_seeds,
            "seed_start": seed_start,
            "threads": threads,
            "frozen_steps": frozen_steps,
            "timing_scope": "Per-seed train() calls; excludes initialization and video recording.",
            "stats": stats,
            "trials": trials,
        }
        text = json.dumps(payload, indent=2, allow_nan=False)
        filename = f"{payload['agent']}.json"
        (archive_dir / filename).write_text(text)
        temporary = latest_dir / f"{filename}.tmp"
        temporary.write_text(text)
        temporary.replace(latest_dir / filename)

    runner = runner_class(selected, max_steps, num_seeds, threads, frozen_steps, latest_dir,
                          seed_start=seed_start)
    runner.run(on_result=save_result)
    saved = [json.loads(path.read_text()) for path in sorted(latest_dir.glob("*.json"))]
    data = {record["method"]: record["trials"] for record in saved}
    plotter = Plotter(env_name, latest_dir / "graphs")
    plotter.plot_ttfr(data)
    plotter.plot_cumulative_rewards(data)
    frozen_data = {
        method: [trial["frozen"] for trial in trials if trial.get("frozen", {}).get("steps", 0) > 0]
        for method, trials in data.items()
    }
    frozen_data = {method: trials for method, trials in frozen_data.items() if trials}
    if frozen_data:
        plotter.plot_frozen(frozen_data)
    else:
        (plotter.output_dir / "frozen.png").unlink(missing_ok=True)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("agents", nargs="+", type=str.lower,
                        choices=[spec["label"].lower() for spec in AGENTS])
    parser.add_argument("env", choices=ENVIRONMENTS)
    parser.add_argument("--max_steps", type=int, default=30000)
    parser.add_argument("--num_seeds", type=int, default=10)
    parser.add_argument("--seed_start", type=int, default=0,
                        help="First seed to run; use the existing seed count when extending results.")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--frozen_steps", type=int, default=5000)
    parser.add_argument("--agent_params", type=json.loads, default={},
                        help='JSON constructor overrides by agent, e.g. {"afmpc": {"epsilon": 0.2}}')
    parser.add_argument("--output_dir", type=Path,
                        help="Save this comparison's data, videos, and plots in a separate directory.")
    args = parser.parse_args(argv)
    return run(args.agents, args.env, args.max_steps, args.num_seeds, args.threads,
               args.frozen_steps, args.agent_params, args.output_dir, args.seed_start)


if __name__ == "__main__":
    main()
