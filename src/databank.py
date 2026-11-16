from collections import deque
from random import choices

import torch


class DataBank:
    def __init__(self, capacity):
        self.transitions = deque(maxlen=capacity)

    def __len__(self):
        return len(self.transitions)

    def add(self, transition):
        self.transitions.append(transition)

    def add_batch(self, states, actions, rewards, dones):
        if not (len(states) - 1 == len(actions) == len(rewards) == len(dones)):
            raise ValueError("Expected one more state than actions, rewards, and dones.")
        self.transitions.extend(zip(states, actions, rewards, states[1:], dones))

    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(
            *choices(self.transitions, k=batch_size)
        )
        return (
            torch.stack([torch.as_tensor(state, dtype=torch.float32) for state in states]),
            torch.as_tensor(actions, dtype=torch.long),
            torch.as_tensor(rewards, dtype=torch.float32),
            torch.stack([torch.as_tensor(state, dtype=torch.float32) for state in next_states]),
            torch.as_tensor(dones, dtype=torch.bool),
        )
