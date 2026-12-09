"""Normalized progress on Panda's control-action clock."""

import gymnasium as gym
import numpy as np


DEFAULT_EPISODE_HORIZON = 100


def episode_progress(completed_actions, horizon):
    """Return one float32 input in [0, 1] for the current observation."""
    if horizon <= 0:
        raise ValueError("The episode horizon must be positive.")
    return np.array([min(1.0, max(0.0, completed_actions / horizon))], dtype=np.float32)


class EpisodeProgressObservation(gym.ObservationWrapper):
    """Count completed control actions, including a terminal partial action."""

    def __init__(self, env, episode_horizon=None):
        super().__init__(env)
        if episode_horizon is None:
            episode_horizon = gym.spec(self.unwrapped.spec.id).max_episode_steps
        self.episode_horizon = episode_horizon
        self.episode_steps = 0
        self.observation_space = gym.spaces.Dict({
            **env.observation_space.spaces,
            "episode_progress": gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32),
        })

    def observation(self, observation):
        horizon = self.episode_horizon or DEFAULT_EPISODE_HORIZON
        return {**observation, "episode_progress": episode_progress(self.episode_steps, horizon)}

    def reset(self, **kwargs):
        self.episode_steps = 0
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_steps += 1
        return self.observation(obs), reward, terminated, truncated, info
