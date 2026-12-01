"""Continuous Mountain Car on three successive crests of the original terrain."""

import math

import numpy as np
from gymnasium import spaces
from gymnasium.envs.classic_control.continuous_mountain_car import Continuous_MountainCarEnv


class MC3Peak(Continuous_MountainCarEnv):
    crests = tuple(math.pi / 6 + i * 2 * math.pi / 3 for i in range(3))

    def __init__(self, power=0.0015, render_mode=None, steepness=0.65):
        super().__init__(render_mode=render_mode)
        self.steepness = steepness
        self.valley_scales = 1 + steepness * np.arange(3)
        self.power = power
        self.goal_position = self.crests[-1]
        self.max_position = self.goal_position + 0.1
        self.high_state = np.array([self.max_position, self.max_speed], dtype=np.float32)
        self.observation_space = spaces.Box(self.low_state, self.high_state)

    def _valley(self, x):
        return np.clip(np.floor((x - self.crests[0]) / (2 * math.pi / 3)) + 1, 0, 2)

    def _height(self, xs):
        base = super()._height(xs)
        depth = (1 - base) * self.valley_scales[self._valley(xs).astype(int)]
        return 1 - depth / (1 + 2 * self.steepness)

    def step(self, action):
        if self.steepness or self.valley_scales[0] != 1:
            x, v = self.state
            valley = min(2, max(0, math.floor((x - self.crests[0]) / (2 * math.pi / 3)) + 1))
            # The parent step supplies the original gravity term and speed clipping.
            self.state = (x, v - 0.0025 * (self.valley_scales[valley] - 1) * math.cos(3 * x))
        return super().step(action)
