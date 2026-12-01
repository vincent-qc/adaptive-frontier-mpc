import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .databank import Databank


class Agent:
    def __init__(self, env, scorer, progress=None, *, horizon=8, num_samples=64,
                 num_elites=8, num_cycles=2, action_repeat=4, filter_threshold=1):
        if any(not isinstance(value, int) or value <= 0 for value in
               (horizon, num_samples, num_elites, num_cycles, action_repeat)):
            raise ValueError("Planning parameters must be positive integers.")
        if num_elites > num_samples:
            raise ValueError("num_elites must not exceed num_samples.")
        if not np.isfinite(filter_threshold) or filter_threshold < 0:
            raise ValueError("filter_threshold must be finite and nonnegative.")
        self.filter_threshold = filter_threshold
        self.has_successful_episode = False
        self.progress = progress
        self.action_repeat = action_repeat
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = 512
        self.bank = Databank(self.state_dim, self.action_dim)
        self.explore_start = 1.0
        self.explore_end = 0.0
        self.bc_weight = 1.0

        self.horizon = horizon
        self.num_cycles = num_cycles
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.previous_plan = None

        # TD3
        self.c = 0.2
        self.a_low = -1
        self.a_high = 1
        self.noise_clip = 0.5

        self.actor = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.action_dim),
            nn.Tanh()
        )

        self.q1 = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1)
        )

        self.q2 = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1)
        )

        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.q1_target = deepcopy(self.q1).requires_grad_(False)
        self.q2_target = deepcopy(self.q2).requires_grad_(False)

        self.dynamics = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.state_dim)
        )

        self.dynamics_optimizer = torch.optim.Adam(
            self.dynamics.parameters(), lr=1e-3)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=3e-4
        )
        self.updates = 0
        self.scorer = scorer

    @torch.no_grad()
    def act(self, state, explore=False, add_noise=True):
        state = torch.as_tensor(state, dtype=torch.float32)
        if explore:
            return self._explore_action(state)
        else:
            action = self.actor(state)
            if add_noise:
                noise = (torch.randn_like(action) * self.c).clamp(
                    -self.noise_clip, self.noise_clip)
                action = action + noise
            return action.clamp(self.a_low, self.a_high)

    def _finish_episode(self, transitions, success, episode_return):
        self.has_successful_episode |= success
        # Threshold uses the raw episode return, before replay reward scaling.
        if success and episode_return >= self.filter_threshold:
            self.bank.all_successes[-transitions:] = True

    def warmup(self, env, num_steps):
        low, high = env.observation_space.low, env.observation_space.high

        def normalize(observation):
            return 2 * (observation - low) / (high - low) - 1

        observation, _ = env.reset()
        state = normalize(observation)
        steps = 0
        episode_transitions = 0
        episode_success = False
        episode_return = 0.0
        while steps < num_steps:
            action = env.action_space.sample()
            reward = 0.0
            for _ in range(min(self.action_repeat, num_steps - steps)):
                observation, value, terminated, truncated, info = env.step(
                    action)
                reward += value
                steps += 1
                episode_success |= bool(
                    info.get("success", info.get("is_success", terminated)))
                if terminated or truncated:
                    break
            episode_return += reward
            next_state = normalize(observation)
            self.bank.add_batch(
                np.stack((state, next_state)), action[None], [
                    reward / 100], [terminated]
            )
            episode_transitions += 1
            self.scorer.observe(state, action)
            if terminated or truncated:
                self._finish_episode(episode_transitions, episode_success, episode_return)
                observation, _ = env.reset()
                state = normalize(observation)
                episode_transitions = 0
                episode_success = False
                episode_return = 0.0
            else:
                state = next_state
        self.scorer.refit()

    def train(self, env, num_steps, update=True):
        low, high = env.observation_space.low, env.observation_space.high

        def normalize(observation):
            return 2 * (observation - low) / (high - low) - 1

        steps = 0
        reward_events = []
        while steps < num_steps:
            observation, _ = env.reset()
            state = normalize(observation)
            self.previous_plan = None
            probability = self.explore_start + \
                (self.explore_end - self.explore_start) * steps / num_steps
            explore = update and (not (self.has_successful_episode or self.bank.all_successes.any().item())
                                  or random.random() < probability)
            episode_transitions = 0
            episode_success = False
            episode_return = 0.0
            while steps < num_steps:
                if update and explore:
                    self.scorer.refresh()
                action = self.act(state, explore=explore,
                                  add_noise=update).numpy()
                reward = 0.0
                for _ in range(min(self.action_repeat, num_steps - steps)):
                    observation, value, terminated, truncated, info = env.step(
                        action)
                    reward += value
                    steps += 1
                    episode_success |= bool(
                        info.get("success", info.get("is_success", terminated)))
                    if update and self.progress is not None and steps % 100 == 0:
                        self.progress.add(100)
                    if value != 0:
                        reward_events.append((steps, float(value)))
                    if terminated or truncated:
                        break
                episode_return += reward
                next_state = normalize(observation)
                if update:
                    self.bank.add_batch(
                        np.stack((state, next_state)), action[None], [
                            reward / 100], [terminated]
                    )
                    episode_transitions += 1
                    if terminated or truncated:
                        self._finish_episode(episode_transitions, episode_success, episode_return)
                    self.scorer.observe(state, action)
                    self.train_step()
                state = next_state
                if terminated or truncated:
                    break
        if update and self.progress is not None and steps % 100:
            self.progress.add(steps % 100)
        return {"steps": steps, "reward_events": reward_events}

    def _dynamics_loss(self, inputs, targets):
        return F.mse_loss(self.dynamics(inputs), targets)

    def train_step(self):
        states, actions, rewards, next_states, dones = self.bank.sample(64)
        inputs = torch.cat((states, actions), dim=-1)

        # Dynamics update
        dynamics_loss = self._dynamics_loss(inputs, next_states - states)
        self.dynamics_optimizer.zero_grad()
        dynamics_loss.backward()
        self.dynamics_optimizer.step()

        self._td3_step(states, actions, rewards, next_states, dones)

    def _td3_step(self, states, actions, rewards, next_states, dones):
        inputs = torch.cat((states, actions), dim=-1)
        # Q net target computation
        with torch.no_grad():
            noise = (torch.randn_like(actions) *
                     0.2).clamp(-self.noise_clip, self.noise_clip)
            next_actions = (self.actor_target(next_states) +
                            noise).clamp(self.a_low, self.a_high)
            next_inputs = torch.cat((next_states, next_actions), dim=-1)
            next_value = torch.minimum(self.q1_target(
                next_inputs), self.q2_target(next_inputs)).squeeze(-1)
            target = rewards + 0.99 * next_value.masked_fill(dones, 0.0)

        # Online Q1, Q2 Update
        critic_loss = F.mse_loss(self.q1(inputs).squeeze(-1), target) + F.mse_loss(
            self.q2(inputs).squeeze(-1), target
        )
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        self.updates += 1

        # Actor Update
        if self.updates % 2 == 0:
            self.actor_optimizer.zero_grad()
            self.q1.requires_grad_(False)
            policy_actions = self.actor(states).clamp(self.a_low, self.a_high)
            actor_loss = - \
                self.q1(torch.cat((states, policy_actions), dim=-1)).mean()
            if self.bc_weight > 0 and self.bank.all_successes.any().item():
                success_states, success_actions, _, _, _ = self.bank.sample(
                    64, successful_only=True)
                actor_loss = actor_loss + self.bc_weight * F.mse_loss(
                    self.actor(success_states), success_actions)
            actor_loss.backward()
            self.actor_optimizer.step()
            self.q1.requires_grad_(True)

            # Target Updates
            with torch.no_grad():
                for target_net, online_net in (
                    (self.actor_target, self.actor), (self.q1_target,
                                                      self.q1), (self.q2_target, self.q2)
                ):
                    for target_param, online_param in zip(target_net.parameters(), online_net.parameters()):
                        target_param.lerp_(online_param, 0.005)

    @torch.no_grad()
    def _explore_action(self, state):
        mean = state.new_zeros((self.horizon, self.action_dim))
        if self.previous_plan is not None:
            mean[:-1] = self.previous_plan[1:]
        std = torch.full_like(mean, 0.65)
        best_score = float("-inf")
        best_action = None

        for _ in range(self.num_cycles):
            noise = torch.randn(
                (self.num_samples, self.horizon, self.action_dim), device=state.device)
            candidates = (mean + std * noise).clamp(self.a_low, self.a_high)
            states = state.expand(self.num_samples, -1)
            trajectory = []
            for actions in candidates.unbind(dim=1):
                inputs = torch.cat((states, actions), dim=-1)
                states = (states + self.dynamics(inputs)).clamp(-1, 1)
                trajectory.append(states)

            # Each trajectory has shape (horizon, state_dim), starting at the successor.
            trajectories = torch.stack(trajectory, dim=1)
            scores = state.new_tensor(
                self.scorer.score_trajectories(trajectories))
            elite_scores, elite_indices = scores.topk(self.num_elites)
            elites = candidates[elite_indices]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0, unbiased=False).clamp_min(0.1)

            if elite_scores[0].item() > best_score:
                best_score = elite_scores[0].item()
                self.previous_plan = elites[0]
                best_action = elites[0, 0]

        return best_action
