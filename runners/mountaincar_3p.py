import gymnasium as gym

from environments.threepeaks import MC3Peak
from .base import Runner


class MountainCar3PeakRunner(Runner):
    @staticmethod
    def make_env(seed=None, render_mode=None):
        return gym.wrappers.TimeLimit(MC3Peak(render_mode=render_mode), max_episode_steps=600)
