import gymnasium as gym

from .base import Runner


class MountainCarRunner(Runner):
    @staticmethod
    def make_env(seed=None, render_mode=None):
        return gym.make("MountainCarContinuous-v0", max_episode_steps=400,
                        render_mode=render_mode)
