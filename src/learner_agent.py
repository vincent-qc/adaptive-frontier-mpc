import random

import numpy as np

from .agent import Agent
from .learner_scorer import LearnerScorer


class LearnerAgent(Agent):
    def __init__(self, env, seed=0, progress=None, *, epsilon=0.2,
                 frontier_bonus=True, residual_weight=0.05, novelty_discount=0.9, **planning_params):
        scorer = LearnerScorer(env.observation_space.shape[0],
                               env.action_space.shape[0], seed=seed, epsilon=epsilon,
                               frontier_bonus=frontier_bonus, residual_weight=residual_weight,
                               novelty_discount=novelty_discount)
        super().__init__(env, scorer, progress=progress, **planning_params)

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
            probability = self.explore_start + (self.explore_end - self.explore_start) * steps / num_steps
            explore = update and (not (self.has_successful_episode or self.bank.all_successes.any().item())
                                  or random.random() < probability)
            if explore:
                self.scorer.select_weights()
            episode_return = 0.0
            episode_transitions = 0
            episode_success = False
            while steps < num_steps:
                if update and explore:
                    self.scorer.refresh()
                action = self.act(state, explore=explore, add_noise=update).numpy()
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
                next_state = normalize(observation)
                if update:
                    self.bank.add_batch(
                        np.stack((state, next_state)), action[None], [reward / 100], [terminated]
                    )
                    episode_transitions += 1
                    if terminated or truncated:
                        self._finish_episode(episode_transitions, episode_success, episode_return)
                    self.scorer.observe(state, action)
                    self.train_step()
                state = next_state
                if terminated or truncated:
                    break
            if update and not explore and (terminated or truncated):
                self.scorer.update(episode_return / 100)
        if update and self.progress is not None and steps % 100:
            self.progress.add(steps % 100)
        return {"steps": steps, "reward_events": reward_events,
                "novelty_weights": self.scorer.weights.tolist(),
                "weight_scores": self.scorer.scores.tolist(),
                "weight_counts": self.scorer.counts.tolist(),
                "weight_history": list(self.scorer.history)}
