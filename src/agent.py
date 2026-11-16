import torch
import torch.nn as nn
import torch.nn.functional as F

from dqn_baseline import DQNBaseline


class Agent(DQNBaseline):
    """Policy and learned models for discrete-action exploration."""

    def __init__(
        self,
        env,
        k: int,
        scorer: nn.Module,
    ) -> None:
        super().__init__(env)
        self.k = k
        self.N = env.observation_spec().shape[0]

        self.dynamics = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.state_dim + 1)
        )

        self.dynamics_optimizer = torch.optim.Adam(self.dynamics.parameters(), lr=1e-3)
        self.scorer = scorer

    @torch.no_grad()
    def act(self, state: torch.Tensor, explore: bool) -> int:
        if explore:
            return self.plan_action(state.to(self.policy[0].weight.device))
        return super().act(state)

    def dynamics_logits(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        encoded_actions = F.one_hot(actions, self.action_dim).to(states.dtype)
        return self.dynamics(torch.cat((states, encoded_actions), dim=-1))

    def plan_action(self, state: torch.Tensor) -> int:
        """Return the first action of the best predicted trajectory."""

        def score_action(trajectory, action, depth):
            current = trajectory[-1]
            action_index = torch.tensor(action, device=current.device)
            next_index = self.dynamics_logits(current, action_index).argmax()
            if next_index.item() == self.state_dim:
                return self.scorer.score(trajectory)

            next_state = F.one_hot(next_index, self.state_dim).to(current.dtype)
            trajectory = [*trajectory, next_state]
            if depth <= 1:
                return self.scorer.score(trajectory)

            return max(
                score_action(trajectory, next_action, depth - 1)
                for next_action in range(self.action_dim)
            )

        return max(
            range(self.action_dim),
            key=lambda action: score_action([state], action, self.k),
        )

    def train(self, d_iters, p_iters):
        trajectory, episode_return = self.collect_episode(epsilon=1.0)
        if hasattr(self.scorer, "observe"):
            for state in trajectory[:-1]:
                self.scorer.observe(state)

        device = self.policy[0].weight.device

        for _ in range(d_iters):
            states, actions, _, next_states, dones = self.bank.sample(32)
            next_indices = next_states.argmax(dim=-1).masked_fill(dones, self.state_dim)
            logits = self.dynamics_logits(states.to(device), actions.to(device))
            loss = F.cross_entropy(logits, next_indices.to(device))

            self.dynamics_optimizer.zero_grad()
            loss.backward()
            self.dynamics_optimizer.step()

        self.update_policy(p_iters)
        return episode_return
