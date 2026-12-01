"""Model-free TD3, with the runner's normalized observations and evaluation API.

Reference: https://github.com/sfujim/TD3
The default random warmup is shortened to 1,000 steps for our experiment budgets.
"""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from src.agent import Agent
from src.databank import Databank


class TD3(Agent):
    def __init__(self, env, seed=0, progress=None, *, start_steps=1000,
                 batch_size=256, exploration_noise=0.1):
        if not isinstance(start_steps, int) or start_steps < 0:
            raise ValueError("start_steps must be a nonnegative integer.")
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if not np.isfinite(exploration_noise) or exploration_noise < 0:
            raise ValueError("exploration_noise must be finite and nonnegative.")
        if not (np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)):
            raise ValueError("TD3 expects actions bounded by [-1, 1].")
        self.progress = progress
        self.start_steps = start_steps
        self.batch_size = batch_size
        self.c = exploration_noise
        self.noise_clip = 0.5
        self.a_low, self.a_high = -1, 1
        self.action_repeat = 1
        self.bc_weight = 0.0
        self.updates = self.total_steps = 0
        self.rng = np.random.default_rng(seed)
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        self.bank = Databank(state_dim, action_dim)

        def network(inputs, outputs):
            return nn.Sequential(nn.Linear(inputs, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, outputs))

        self.actor = nn.Sequential(network(state_dim, action_dim), nn.Tanh())
        self.q1 = network(state_dim + action_dim, 1)
        self.q2 = network(state_dim + action_dim, 1)
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.q1_target = deepcopy(self.q1).requires_grad_(False)
        self.q2_target = deepcopy(self.q2).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=3e-4)

    @torch.no_grad()
    def act(self, state, explore=False, add_noise=True):
        action = self.actor(torch.as_tensor(state, dtype=torch.float32))
        if add_noise:
            action = action + self.c * torch.randn_like(action)
        return action.clamp(self.a_low, self.a_high)

    def train_step(self):
        # Reuse twin critics, target smoothing, and delayed actor/target updates.
        self._td3_step(*self.bank.sample(self.batch_size))

    def train(self, env, num_steps, update=True):
        low, high = env.observation_space.low, env.observation_space.high
        observation, _ = env.reset()
        state = 2 * (observation - low) / (high - low) - 1
        reward_events = []
        for step in range(1, num_steps + 1):
            if update and self.total_steps < self.start_steps:
                action = self.rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
            else:
                action = self.act(state, add_noise=update).numpy()
            observation, reward, terminated, truncated, _ = env.step(action)
            next_state = 2 * (observation - low) / (high - low) - 1
            if reward != 0:
                reward_events.append((step, float(reward)))
            if update:
                # Raw task rewards; time-limit truncation still bootstraps.
                self.bank.add_batch(np.stack((state, next_state)), action[None],
                                    [reward], [terminated])
                self.total_steps += 1
                if self.total_steps > self.start_steps:
                    self.train_step()
                if self.progress is not None and step % 100 == 0:
                    self.progress.add(100)
            state = next_state
            if (terminated or truncated) and step < num_steps:
                observation, _ = env.reset()
                state = 2 * (observation - low) / (high - low) - 1
        if update and self.progress is not None and num_steps % 100:
            self.progress.add(num_steps % 100)
        return {"steps": num_steps, "reward_events": reward_events}
