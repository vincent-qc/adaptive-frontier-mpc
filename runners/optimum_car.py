import gymnasium as gym

from environments.optimum_car import OptimumCar
from .base import Runner


class OptimumCarRunner(Runner):
    @staticmethod
    def make_env(seed=None, render_mode=None):
        return gym.wrappers.TimeLimit(OptimumCar(render_mode=render_mode), max_episode_steps=999)
