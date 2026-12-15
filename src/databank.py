import torch


class Databank:
    def __init__(self, state_size, action_size, capacity=50000):
        if capacity < 0:
            raise ValueError("Capacity must be nonnegative.")
        self.capacity = capacity
        self.all_states = torch.empty((0, state_size), dtype=torch.float32)
        self.all_next_states = torch.empty_like(self.all_states)
        self.all_actions = torch.empty((0, action_size), dtype=torch.float32)
        self.all_rewards = torch.empty(0, dtype=torch.float32)
        self.all_dones = torch.empty(0, dtype=torch.bool)
        self.all_successes = torch.empty(0, dtype=torch.bool)

    def add_batch(self, states, actions, rewards, dones, successes=None):
        states = torch.as_tensor(states, dtype=self.all_states.dtype)
        actions = torch.as_tensor(actions, dtype=self.all_actions.dtype)
        rewards = torch.as_tensor(rewards, dtype=self.all_rewards.dtype)
        dones = torch.as_tensor(dones, dtype=self.all_dones.dtype)

        transitions = rewards.numel()
        successes = (torch.zeros(transitions, dtype=torch.bool) if successes is None
                     else torch.as_tensor(successes, dtype=torch.bool))
        old_start = max(0, len(self.all_states) + transitions - self.capacity)
        new_start = max(0, transitions - self.capacity)
        self.all_states = torch.cat(
            (self.all_states[old_start:], states[new_start:-1]))
        self.all_next_states = torch.cat(
            (self.all_next_states[old_start:], states[new_start + 1:])
        )
        self.all_actions = torch.cat(
            (self.all_actions[old_start:], actions[new_start:]))
        self.all_rewards = torch.cat(
            (self.all_rewards[old_start:], rewards[new_start:]))
        self.all_dones = torch.cat(
            (self.all_dones[old_start:], dones[new_start:]))
        self.all_successes = torch.cat(
            (self.all_successes[old_start:], successes[new_start:]))

    def sample(self, batch_size: int = 32, successful_only=False):
        indices = (torch.where(self.all_successes)[0] if successful_only
                   else torch.arange(len(self.all_states)))
        indices = indices[torch.randperm(len(indices))[:batch_size]]
        return (
            self.all_states[indices],
            self.all_actions[indices],
            self.all_rewards[indices],
            self.all_next_states[indices],
            self.all_dones[indices],
        )
