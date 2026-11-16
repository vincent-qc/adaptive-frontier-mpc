import random
from copy import deepcopy
from math import prod

import torch
import torch.nn as nn
import torch.nn.functional as F

from databank import DataBank


class DQNBaseline(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.state_dim = prod(env.observation_spec().shape)
        self.action_dim = env.action_spec().num_values
        self.hidden_dim = 256
        self.policy = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )
        self.target_policy = deepcopy(self.policy).requires_grad_(False)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=1e-3)
        self.gamma = 0.99
        self.target_update_interval = 100
        self.policy_updates = 0
        self.bank = DataBank(capacity=50000)

    def forward(self, states):
        return self.policy(states)

    @torch.no_grad()
    def act(self, state, explore=False):
        if explore:
            return random.randrange(self.action_dim)
        state = state.to(self.policy[0].weight.device)
        return self(state.unsqueeze(0)).argmax(dim=-1).item()

    def collect_episode(self, epsilon):
        step = self.env.reset()
        states = [torch.as_tensor(step.observation, dtype=torch.float32).flatten()]
        actions, rewards, dones = [], [], []

        while not step.last():
            action = self.act(states[-1], explore=random.random() < epsilon)
            step = self.env.step(action)
            states.append(torch.as_tensor(step.observation, dtype=torch.float32).flatten())
            actions.append(action)
            rewards.append(step.reward)
            dones.append(step.last())

        self.bank.add_batch(states, actions, rewards, dones)
        return states, sum(rewards)

    def update_policy(self, p_iters):
        device = self.policy[0].weight.device
        for _ in range(p_iters):
            states, actions, rewards, next_states, dones = (
                tensor.to(device) for tensor in self.bank.sample(32)
            )
            chosen_values = self(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_values = self.target_policy(next_states).max(dim=1).values
                targets = rewards + self.gamma * next_values.masked_fill(dones, 0.0)
            loss = F.smooth_l1_loss(chosen_values, targets)

            self.policy_optimizer.zero_grad()
            loss.backward()
            self.policy_optimizer.step()
            self.policy_updates += 1
            if self.policy_updates % self.target_update_interval == 0:
                self.target_policy.load_state_dict(self.policy.state_dict())

    def train_episode(self, p_iters, epsilon):
        _, episode_return = self.collect_episode(epsilon)
        self.update_policy(p_iters)
        return episode_return
