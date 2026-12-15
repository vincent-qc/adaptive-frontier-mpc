import gymnasium as gym
import numpy as np


class PointMaze(gym.wrappers.TransformObservation):
    """Large PointMaze with fixed start/goal cells and seeded position jitter."""

    def __init__(self, seed=None, render_mode=None):
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
        self.map_name = "PointMaze_Large-v3"
        env = gym.make(self.map_name, continuing_task=False, max_episode_steps=400,
                       render_mode=render_mode)
        # Fix the task across run seeds while retaining seeded position jitter.
        observation, _ = env.reset(seed=1)
        maze = env.unwrapped.maze
        self.reset_cell = maze.cell_xy_to_rowcol(observation["achieved_goal"])
        self.goal_cell = maze.cell_xy_to_rowcol(observation["desired_goal"])
        bounds = np.array([maze.x_map_center, maze.y_map_center, 5, 5], dtype=np.float32)
        super().__init__(
            env, lambda obs: np.clip(obs["observation"], -bounds, bounds).astype(np.float32),
            gym.spaces.Box(-bounds, bounds))

    def reset(self, *, seed=None, options=None):
        options = {**(options or {}), "reset_cell": self.reset_cell, "goal_cell": self.goal_cell}
        return super().reset(seed=seed, options=options)
