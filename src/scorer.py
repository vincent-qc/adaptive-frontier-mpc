import math

from torch import Tensor


def state_key(state):
    values = state.tolist() if isinstance(state, Tensor) else state
    return tuple(int(value) for value in values)


class Scorer:
    def __init__(self):
        self.alpha = 0.9
        self.data = {}

    def observe(self, state):
        key = state_key(state)
        self.data[key] = self.data.get(key, 0) + 1

    def score(self, trajectory):

        total_score = 0

        for t, state in enumerate(trajectory):
            int_state = state_key(state)
            n = self.data.get(int_state, 0)
            state_score = 1 / math.sqrt(n + 1)
            total_score += (self.alpha ** t) * state_score

        return total_score / len(state)
