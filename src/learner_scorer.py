import numpy as np
import torch
from scipy.spatial import cKDTree


class LearnerScorer:
    def __init__(self, state_dim, action_dim, seed=0, epsilon=0.2, *,
                 frontier_bonus=True, residual_weight=0.05, novelty_discount=0.9):
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between zero and one.")
        if not isinstance(frontier_bonus, bool):
            raise ValueError("frontier_bonus must be a boolean.")
        if not np.isfinite(residual_weight) or residual_weight < 0:
            raise ValueError("residual_weight must be finite and nonnegative.")
        if not np.isfinite(novelty_discount) or not 0 <= novelty_discount <= 1:
            raise ValueError("novelty_discount must be finite and between zero and one.")
        self.novelty_discount = novelty_discount
        self.frontier_bonus = frontier_bonus
        self.residual_weight = residual_weight
        self.groups = (slice(0, state_dim // 2),
                       slice(state_dim // 2, state_dim))
        self.trees = [None, None]
        self.states = []
        self.bandwidth = 0.18
        self.indexed = 0
        self.rng = np.random.default_rng(seed)
        self.epsilon = epsilon
        self.weight_options = np.linspace(0, 1, 5)
        self.weights = np.array([0.5, 0.5])
        self.scores = np.zeros(5)
        self.counts = np.zeros(5, dtype=int)
        self.selections = np.zeros(5, dtype=int)
        self.active_arm = None
        self.history = []

    def select_weights(self):
        untried = np.flatnonzero(self.selections == 0)
        if len(untried):
            candidates = untried
        elif self.rng.random() < self.epsilon:
            candidates = np.arange(len(self.weight_options))
        else:
            candidates = np.flatnonzero(self.scores == self.scores.max())
        arm = int(self.rng.choice(candidates))
        self.selections[arm] += 1
        self.active_arm = arm
        weight = self.weight_options[arm]
        self.weights = np.array([weight, 1 - weight])
        return self.weights.copy()

    def update(self, gain):
        """Update the latest exploration choice from each completed TD3 episode."""
        if self.active_arm is None:
            return
        arm = self.active_arm
        gain = float(gain)
        self.counts[arm] += 1
        self.scores[arm] += (gain - self.scores[arm]) / self.counts[arm]
        self.history.append({"weights": self.weights.tolist(), "gain": gain})

    def observe(self, state, action):
        self.states.append(np.asarray(state).copy())

    def refit(self):
        self.trees = [
            cKDTree(np.stack(self.states)[
                    :, group] / self.bandwidth) if self.states else None
            for group in self.groups
        ]
        self.indexed = len(self.states)

    def refresh(self):
        if self.trees[0] is None or len(self.states) - self.indexed >= 32:
            self.refit()

    def score_state(self, state, k=16):
        if isinstance(state, torch.Tensor):
            state = state.detach().cpu().numpy()
        state = np.asarray(state)
        queries = np.atleast_2d(state)
        novelty = np.zeros(len(queries))
        for group, tree, weight in zip(self.groups, self.trees, self.weights):
            if tree is None:
                novelty += weight
            else:
                distances, _ = tree.query(
                    queries[:, group] / self.bandwidth, k=k, distance_upper_bound=3.0)
                counts = np.exp(-0.5 * distances.reshape(len(queries), k)
                                ** 2).sum(axis=-1)
                novelty += weight / np.sqrt(1 + counts)
        return novelty[0].item() if state.ndim == 1 else novelty

    def score_trajectory(self, trajectory):
        """Score predicted successor states, with one bonus at the first frontier."""
        if isinstance(trajectory, torch.Tensor):
            trajectory = trajectory.detach().cpu().numpy()
        return float(self.score_trajectories(np.asarray(trajectory)[None])[0])

    def score_trajectories(self, trajectories):
        """Score (batch, horizon, state) trajectories in one query per state group."""
        if isinstance(trajectories, torch.Tensor):
            trajectories = trajectories.detach().cpu().numpy()
        trajectories = np.asarray(trajectories)
        batch, horizon, dimensions = trajectories.shape
        if horizon == 0:
            raise ValueError("Expected at least one state-action pair.")
        novelty = self.score_state(
            trajectories.reshape(-1, dimensions)).reshape(batch, horizon)
        discounted = self.novelty_discount ** np.arange(horizon) * novelty
        frontiers = novelty >= 0.75
        frontier_bonus = discounted[np.arange(
            batch), frontiers.argmax(axis=1)] * frontiers.any(axis=1)
        return (self.frontier_bonus * frontier_bonus
                + (self.residual_weight / horizon) * discounted.sum(axis=1))
