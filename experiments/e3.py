"""Neural-E3 adaptation: disagreement CEM exploration, followed by TD3 exploitation.

Uses the shared TD3 learner and matches AFMPC's total dynamics parameter budget.
The original paper uses discrete actions and tree search; this version uses CEM.
Reference: https://arxiv.org/abs/1911.00617 (Sections 2 and 4).
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.agent import Agent


class NeuralE3(Agent):
    def __init__(self, env, seed=0, progress=None, *, ensemble_size=4,
                 disagreement_threshold=0.6, min_explore_steps=800,
                 switch_patience=3, dynamics_lr=3e-4, **planning_params):
        if ensemble_size < 2 or min_explore_steps < 0 or switch_patience < 1:
            raise ValueError("Need at least two models, nonnegative minimum steps, and positive patience.")
        if disagreement_threshold < 0 or dynamics_lr <= 0:
            raise ValueError("Need a nonnegative disagreement threshold and positive learning rate.")
        super().__init__(env, scorer=None, progress=progress, **planning_params)
        budget = sum(parameter.numel() for parameter in self.dynamics.parameters())
        coefficient = 2 * self.state_dim + self.action_dim + 2
        width = max(1, round((math.sqrt(coefficient ** 2 + 4 *
                              (budget / ensemble_size - self.state_dim)) - coefficient) / 2))
        self.dynamics = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.state_dim + self.action_dim, width), nn.GELU(),
                nn.Linear(width, width), nn.GELU(), nn.Linear(width, self.state_dim)
            ) for _ in range(ensemble_size)
        ])
        self.dynamics_optimizer = torch.optim.Adam(self.dynamics.parameters(), lr=dynamics_lr)
        self.rng = np.random.default_rng(seed)
        self.disagreement_threshold = disagreement_threshold
        self.min_explore_steps = min_explore_steps
        self.switch_patience = switch_patience
        self.phase = "explore"
        self.total_steps = 0
        self.switch_step = None
        self.low_disagreement_episodes = 0
        self.last_disagreement = None
        pairs = torch.triu_indices(ensemble_size, ensemble_size, offset=1)
        self.model_pairs = pairs[0], pairs[1]

    def _dynamics_loss(self, inputs, targets):
        # Independent bootstrap minibatches preserve diversity across the ensemble.
        loss = inputs.new_zeros(())
        for model in self.dynamics:
            indices = self.rng.integers(len(inputs), size=len(inputs))
            loss = loss + F.mse_loss(model(inputs[indices]), targets[indices])
        return loss

    @torch.no_grad()
    def score_trajectories(self, state, candidates):
        states = state.expand(len(self.dynamics), len(candidates), -1)
        left, right = self.model_pairs
        disagreement = state.new_zeros((len(left), len(candidates)))
        for actions in candidates.unbind(dim=1):
            states = torch.stack([
                (current + model(torch.cat((current, actions), dim=-1))).clamp(-1, 1)
                for model, current in zip(self.dynamics, states)
            ])
            disagreement += (states[left] - states[right]).square().mean(dim=-1).sqrt()
        # Max of each pair's full-horizon sum, rather than changing pairs at every step.
        return disagreement.max(dim=0).values

    @torch.no_grad()
    def _explore_action(self, state):
        mean = state.new_zeros((self.horizon, self.action_dim))
        if self.previous_plan is not None:
            mean[:-1] = self.previous_plan[1:]
        std = torch.full_like(mean, 0.65)
        best_score = float("-inf")
        best_action = None
        for _ in range(self.num_cycles):
            noise = torch.randn((self.num_samples, self.horizon, self.action_dim), device=state.device)
            candidates = (mean + std * noise).clamp(self.a_low, self.a_high)
            scores = self.score_trajectories(state, candidates)
            elite_scores, elite_indices = scores.topk(self.num_elites)
            elites = candidates[elite_indices]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0, unbiased=False).clamp_min(0.1)
            if elite_scores[0].item() > best_score:
                best_score = elite_scores[0].item()
                self.previous_plan = elites[0]
                best_action = elites[0, 0]
        self.last_disagreement = best_score
        return best_action

    def warmup(self, env, num_steps):
        """Collect random transitions and train the ensemble within the supplied budget."""
        low, high = env.observation_space.low, env.observation_space.high
        observation, _ = env.reset()
        state = 2 * (observation - low) / (high - low) - 1
        steps = 0
        while steps < num_steps:
            action = env.action_space.sample()
            reward = 0.0
            for _ in range(min(self.action_repeat, num_steps - steps)):
                observation, value, terminated, truncated, _ = env.step(action)
                reward += value
                steps += 1
                if terminated or truncated:
                    break
            next_state = 2 * (observation - low) / (high - low) - 1
            self.bank.add_batch(np.stack((state, next_state)), action[None],
                                [reward / 100], [terminated])
            states, actions, _, next_states, _ = self.bank.sample(64)
            inputs = torch.cat((states, actions), dim=-1)
            self.dynamics_optimizer.zero_grad()
            self._dynamics_loss(inputs, next_states - states).backward()
            self.dynamics_optimizer.step()
            if terminated or truncated:
                observation, _ = env.reset()
                state = 2 * (observation - low) / (high - low) - 1
            else:
                state = next_state
        self.total_steps += steps

    def train(self, env, num_steps, update=True):
        low, high = env.observation_space.low, env.observation_space.high
        steps = 0
        reward_events = []
        phase_checks = []
        while steps < num_steps:
            observation, _ = env.reset()
            state = 2 * (observation - low) / (high - low) - 1
            self.previous_plan = None
            episode_transitions = 0
            episode_success = False
            episode_return = 0.0
            while steps < num_steps:
                explore = update and self.phase == "explore"
                action = self.act(state, explore=explore, add_noise=update).numpy()
                # Check the strongest plan at the episode's initial state; switch only once.
                if explore and episode_transitions == 0 and self.total_steps >= self.min_explore_steps:
                    phase_checks.append((self.total_steps, self.last_disagreement))
                    if self.last_disagreement <= self.disagreement_threshold:
                        self.low_disagreement_episodes += 1
                    else:
                        self.low_disagreement_episodes = 0
                    if self.low_disagreement_episodes >= self.switch_patience:
                        self.phase = "exploit"
                        self.switch_step = self.total_steps
                        self.previous_plan = None
                        action = self.act(state, explore=False).numpy()
                transition_start = steps
                reward = 0.0
                for _ in range(min(self.action_repeat, num_steps - steps)):
                    observation, value, terminated, truncated, info = env.step(action)
                    reward += value
                    steps += 1
                    episode_success |= bool(info.get("success", info.get("is_success", terminated)))
                    if update and self.progress is not None and steps % 100 == 0:
                        self.progress.add(100)
                    if value != 0:
                        reward_events.append((steps, float(value)))
                    if terminated or truncated:
                        break
                episode_return += reward
                next_state = 2 * (observation - low) / (high - low) - 1
                if update:
                    self.bank.add_batch(np.stack((state, next_state)), action[None],
                                        [reward / 100], [terminated])
                    episode_transitions += 1
                    if terminated or truncated:
                        self._finish_episode(episode_transitions, episode_success, episode_return)
                    self.train_step()
                    self.total_steps += steps - transition_start
                state = next_state
                if terminated or truncated:
                    break
        if update and self.progress is not None and steps % 100:
            self.progress.add(steps % 100)
        return {"steps": steps, "reward_events": reward_events,
                "phase": self.phase, "switch_step": self.switch_step,
                "phase_checks": phase_checks}
