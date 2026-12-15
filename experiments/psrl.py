from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.databank import Databank


def network(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, 64), nn.SiLU(),
        nn.Linear(64, 32), nn.SiLU(),
        nn.Linear(32, output_dim),
    )


class MPCPSRL:
    def __init__(self, env, seed=0, horizon=8, *, reward_noise=0.30, dynamics_noise=0.10, progress=None):
        self.progress = progress
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        self.state_dim = state_dim
        self.bank = Databank(state_dim, action_dim)
        self.num_cycles = 2
        self.num_samples = 64
        self.num_elites = 8
        self.reward_noise = reward_noise
        self.dynamics_noise = dynamics_noise
        self.action_dim = action_dim
        self.horizon = horizon
        self.rng = np.random.default_rng([seed, 4])
        self.posterior_rng = np.random.default_rng([seed, 5])
        self.seed = seed
        self.previous_plan = None
        self.dynamics = network(state_dim + action_dim, state_dim)
        self.reward = network(state_dim + action_dim, 1)
        self.optimizer = torch.optim.Adam(
            list(self.dynamics.parameters()) + list(self.reward.parameters()), lr=1e-3
        )
        self.sampled_weights = None

    def update(self, states, actions, next_states, rewards):
        pairs = torch.cat((states, actions), dim=-1)
        loss = F.mse_loss(self.dynamics(pairs), next_states - states)
        loss = loss + F.mse_loss(self.reward(pairs).squeeze(-1), rewards)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    @staticmethod
    def features(encoder, pairs):
        x = encoder(pairs)
        return torch.cat((x, torch.ones_like(x[:, :1])), dim=-1)

    def posterior_weights(self, model, pairs, targets, noise, sample):
        features = self.features(model[:-1], pairs).numpy().astype(np.float64)
        precision = features.T @ features / noise ** 2 + np.eye(features.shape[1])
        chol = np.linalg.cholesky(precision)
        weights = np.linalg.solve(chol.T, np.linalg.solve(chol, features.T @ targets / noise ** 2))
        if sample:
            normal = self.posterior_rng.standard_normal(weights.shape)
            weights += np.linalg.solve(chol.T, normal)
        return torch.from_numpy(weights.astype(np.float32))

    @torch.no_grad()
    def weights(self, pairs, next_states, rewards, *, sample):
        inputs = torch.from_numpy(pairs)
        deltas = next_states - pairs[:, :next_states.shape[1]]
        dynamics = self.posterior_weights(self.dynamics, inputs, deltas, self.dynamics_noise, sample)
        reward = self.posterior_weights(self.reward, inputs, rewards[:, None], self.reward_noise, sample)
        return dynamics, reward

    def start_episode(self, pairs, next_states, rewards):
        self.previous_plan = None
        self.sampled_weights = self.weights(pairs, next_states, rewards, sample=True)
        # Freeze the feature maps as well as the sampled heads for this episode.
        self.rollout_dynamics = deepcopy(self.dynamics[:-1])
        self.rollout_reward = deepcopy(self.reward[:-1])

    @torch.no_grad()
    def score_sequences(self, state, candidates):
        states = torch.from_numpy(state).expand(len(candidates), -1)
        dynamics, reward = self.sampled_weights
        scores = torch.zeros(len(candidates), dtype=states.dtype)
        for step, actions in enumerate(candidates.transpose(1, 0, 2)):
            inputs = torch.cat((states, torch.from_numpy(actions)), dim=-1)
            scores += (self.features(self.rollout_reward, inputs) @ reward).squeeze(-1)
            if step + 1 < self.horizon:
                delta = self.features(self.rollout_dynamics, inputs) @ dynamics
                states = (states + delta).clamp(-1, 1)
        return scores.numpy()

    def act(self, state):
        shape = (self.horizon, self.action_dim)
        mean = np.zeros(shape, dtype=np.float32)
        if self.previous_plan is not None:
            mean[:-1] = self.previous_plan[1:]
        spread = np.full(shape, 0.65, dtype=np.float32)
        best_score = -np.inf
        best_action = None
        for _ in range(self.num_cycles):
            noise = self.rng.standard_normal((self.num_samples,) + shape, dtype=np.float32)
            candidates = np.clip(mean + spread * noise, -1, 1)
            scores = self.score_sequences(state, candidates)
            elites = candidates[np.argpartition(scores, -self.num_elites)[-self.num_elites:]]
            mean = elites.mean(axis=0)
            spread = np.maximum(elites.std(axis=0), 0.1)
            best = scores.argmax()
            if scores[best] > best_score:
                best_score = scores[best]
                self.previous_plan = candidates[best]
                best_action = candidates[best, 0]
        return best_action

    def train_step(self):
        states, actions, rewards, next_states, _ = self.bank.sample(64)
        self.update(states, actions, next_states, rewards)

    def warmup(self, env, num_steps):
        low, high = env.observation_space.low, env.observation_space.high

        def normalize(observation):
            return 2 * (observation - low) / (high - low) - 1

        observation, _ = env.reset()
        state = normalize(observation)
        steps = 0
        while steps < num_steps:
            action = env.action_space.sample()
            observation, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            next_state = normalize(observation)
            self.bank.add_batch(
                np.stack((state, next_state)), action[None], [reward / 100], [terminated]
            )
            if len(self.bank.all_states) >= 64:
                self.train_step()
            if terminated or truncated:
                observation, _ = env.reset()
                state = normalize(observation)
            else:
                state = next_state

    def train(self, env, num_steps, update=True):
        low, high = env.observation_space.low, env.observation_space.high

        def normalize(observation):
            return 2 * (observation - low) / (high - low) - 1

        steps = 0
        reward_events = []
        while steps < num_steps:
            observation, _ = env.reset()
            state = normalize(observation)
            pairs = torch.cat((self.bank.all_states, self.bank.all_actions), dim=-1).numpy()
            self.start_episode(pairs, self.bank.all_next_states.numpy(), self.bank.all_rewards.numpy())
            while steps < num_steps:
                action = self.act(state)
                observation, reward, terminated, truncated, _ = env.step(action)
                steps += 1
                if update and self.progress is not None and steps % 100 == 0:
                    self.progress.add(100)
                if reward != 0:
                    reward_events.append((steps, float(reward)))
                next_state = normalize(observation)
                if update:
                    self.bank.add_batch(
                        np.stack((state, next_state)), action[None], [reward / 100], [terminated]
                    )
                    if len(self.bank.all_states) >= 64:
                        self.train_step()
                state = next_state
                if terminated or truncated:
                    break
        if update and self.progress is not None and steps % 100:
            self.progress.add(steps % 100)
        return {"steps": steps, "reward_events": reward_events}
