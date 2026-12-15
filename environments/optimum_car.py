"""Sparse LocalOptimumCar from Griesbach and D'Eramo (2025).

Reference: https://github.com/Sebastian-Griesbach/SEE/blob/main/see/environments/local_optima_continuous_mountain_car.py
"""

import numpy as np
from gymnasium.envs.classic_control.continuous_mountain_car import Continuous_MountainCarEnv


class OptimumCar(Continuous_MountainCarEnv):
    """Terminal rewards: 10 for the easy left goal, 100 for the right goal."""

    false_goal_position = -1.1

    def step(self, action):
        observation, _, optimal, truncated, info = super().step(action)
        position, velocity = self.state
        suboptimal = bool(position <= self.false_goal_position and velocity <= self.goal_velocity)
        terminated = optimal or suboptimal
        reward = 100.0 if optimal else 10.0 if suboptimal else 0.0
        info.update(success=terminated, optimal_goal=optimal, suboptimal_goal=suboptimal)
        return observation, reward, terminated, truncated, info

    def render(self):
        frame = super().render()
        if self.render_mode not in ("human", "rgb_array"):
            return frame
        import pygame

        scale = self.screen_width / (self.max_position - self.min_position)
        x = int((self.false_goal_position - self.min_position) * scale)
        y = self.screen_height - int(self._height(self.false_goal_position) * scale) - 1
        pygame.draw.line(self.screen, (0, 0, 0), (x, y), (x, y - 50))
        pygame.draw.polygon(self.screen, (204, 0, 0),
                            [(x, y - 50), (x, y - 40), (x + 25, y - 45)])
        if self.render_mode == "human":
            pygame.display.flip()
            return None
        return np.transpose(np.array(pygame.surfarray.pixels3d(self.screen)), (1, 0, 2))
