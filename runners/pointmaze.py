from environments.pointmaze import PointMaze
from .base import Runner


class PointMazeRunner(Runner):
    @staticmethod
    def make_env(seed=None, render_mode=None):
        return PointMaze(seed=seed, render_mode=render_mode)
