from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
import random
from time import perf_counter
import warnings

import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

from experiments.psrl import MPCPSRL
from src.agent import Agent
from src.progress import ProgressManager


warnings.filterwarnings(
    "ignore",
    message=r".*Overwriting existing videos.*",
    category=UserWarning,
    module=r"gymnasium\.wrappers\.rendering",
)


class Runner:
    def __init__(self, agents, max_steps, num_seeds, threads, frozen_steps, output_dir, seed_start=0):
        self.agents = agents
        self.max_steps = max_steps
        self.num_seeds = num_seeds
        self.threads = threads
        self.frozen_steps = frozen_steps
        self.output_dir = Path(output_dir)
        self.seed_start = seed_start

    def run_seed(self, spec, seed, progress=None, video_path=None):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env = self.make_env(seed=seed)
        try:
            env.reset(seed=seed)
            env.action_space.seed(seed)
            agent = spec["factory"](env, seed=seed, progress=progress, **spec["params"])
            start = perf_counter()
            result = agent.train(env, self.max_steps)
            result["elapsed_seconds"] = perf_counter() - start
            result["seed"] = seed
            if hasattr(env, "map_name"):
                result["map"] = env.get_wrapper_attr("map_name")
            if self.frozen_steps > 0:
                env.reset(seed=seed)
                start = perf_counter()
                result["frozen"] = agent.train(env, self.frozen_steps, update=False)
                result["frozen"]["elapsed_seconds"] = perf_counter() - start
        finally:
            env.close()
        if video_path is not None:
            self.record_rollout(agent, seed, video_path)
        return result

    @torch.no_grad()
    def record_rollout(self, agent, seed, video_path):
        video_path = Path(video_path)
        env = gym.wrappers.RecordVideo(
            self.make_env(seed=seed, render_mode="rgb_array"),
            video_folder=str(video_path.parent), name_prefix=video_path.stem,
            episode_trigger=lambda episode: episode == 0, disable_logger=True)
        try:
            observation, _ = env.reset(seed=seed)
            low, high = env.observation_space.low, env.observation_space.high
            if isinstance(agent, Agent):
                agent.previous_plan = None
            elif isinstance(agent, MPCPSRL):
                pairs = torch.cat(
                    (agent.bank.all_states, agent.bank.all_actions), dim=-1).numpy()
                agent.start_episode(
                    pairs, agent.bank.all_next_states.numpy(), agent.bank.all_rewards.numpy())

            steps = 0
            episode_limit = env.get_wrapper_attr("_max_episode_steps")
            while steps < episode_limit:
                state = 2 * (observation - low) / (high - low) - 1
                if isinstance(agent, Agent):
                    action = agent.act(state, explore=False,
                                       add_noise=False).numpy()
                elif isinstance(agent, MPCPSRL):
                    action = agent.act(state)
                for _ in range(min(getattr(agent, "action_repeat", 1), episode_limit - steps)):
                    observation, _, terminated, truncated, _ = env.step(action)
                    steps += 1
                    if terminated or truncated:
                        break
                if terminated or truncated:
                    break
        finally:
            env.close()
        recorded = video_path.parent / f"{video_path.stem}-episode-0.mp4"
        recorded.replace(video_path)

    def run(self, on_result=None):
        results = []
        context = get_context("spawn")
        with ProgressManager(ctx=context) as manager, ProcessPoolExecutor(
                self.threads, mp_context=context, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            progress = {spec["name"]: manager.Progress(self.max_steps * self.num_seeds)
                        for spec in self.agents}
            for spec in self.agents:
                trials = [None] * self.num_seeds
                futures = {pool.submit(
                    self.run_seed, spec, seed, progress[spec["name"]],
                    self.output_dir / f"{spec['label'].lower()}.mp4" if seed == self.seed_start else None): seed
                    for seed in range(self.seed_start, self.seed_start + self.num_seeds)}
                with tqdm(total=self.max_steps * self.num_seeds, desc=spec["label"], unit="step") as bar:
                    while futures:
                        done, _ = wait(futures, timeout=0.2, return_when=FIRST_COMPLETED)
                        for future in done:
                            trials[futures.pop(future) - self.seed_start] = future.result()
                        metrics = progress[spec["name"]].get_progress()
                        if metrics["current"] > bar.n:
                            bar.update(metrics["current"] - bar.n)
                result = {"method": spec["name"], "trials": trials}
                results.append(result)
                if on_result is not None:
                    on_result(result)
        return results
