"""Expose the manipulated box's body-frame collision dimensions in Gym observations."""

import gymnasium as gym
import numpy as np
import panda_gym  # Registers the Panda environments.
import pybullet
from numbers import Integral

if __package__:
    from .contact_environment import ContactTask
    from .goal_boundary import GoalBoundary
    from .episode_clock import DEFAULT_EPISODE_HORIZON, EpisodeProgressObservation
    from .reward_rules import DEFAULT_RELEASE_PENALTY_MODE, DEFAULT_WEIGHTS
else:
    from contact_environment import ContactTask
    from goal_boundary import GoalBoundary
    from episode_clock import DEFAULT_EPISODE_HORIZON, EpisodeProgressObservation
    from reward_rules import DEFAULT_RELEASE_PENALTY_MODE, DEFAULT_WEIGHTS


def full_box_size(sim):
    shapes = sim.physics_client.getCollisionShapeData(sim._bodies_idx["object"], -1)
    if len(shapes) != 1 or shapes[0][2] != pybullet.GEOM_BOX:
        raise ValueError("The manipulated body must have a single base-link box collision shape.")
    # PyBullet reports full side lengths for GEOM_BOX; world-frame AABBs vary with rotation.
    size = np.asarray(shapes[0][3], dtype=np.float32)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError(f"Invalid body-frame box dimensions in metres: {size}")
    return size


class ObjectSizeObservation(EpisodeProgressObservation):
    def __init__(self, env, episode_horizon=None):
        super().__init__(env, episode_horizon)
        self.goal_boundary = None
        self.observation_space = gym.spaces.Dict({
            **self.observation_space.spaces,
            "object_size": gym.spaces.Box(0, np.inf, shape=(3,), dtype=np.float32),
            "gripper_quat": gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float64),
        })

    def observation(self, observation):
        sim = self.unwrapped.sim
        robot = self.unwrapped.robot
        size = full_box_size(sim)
        if sim.render_mode == "human":
            if self.goal_boundary is None:
                self.goal_boundary = GoalBoundary(self.unwrapped.task, size)
            else:
                self.goal_boundary.sync()
        return {**super().observation(observation), "object_size": size,
                "gripper_quat": sim.get_link_orientation(robot.body_name, robot.ee_link)}


def make_env(env_id="PandaPickAndPlace-v3", *, weights=DEFAULT_WEIGHTS, native=False, render_mode="rgb_array",
             observe_holding=False, episode_horizon=DEFAULT_EPISODE_HORIZON, goal_tolerance=None,
             release_penalty_mode=DEFAULT_RELEASE_PENALTY_MODE):
    """Create the contact task or a native task with optional grasp sensing."""
    if isinstance(episode_horizon, bool) or not isinstance(episode_horizon, Integral) or episode_horizon < 1:
        raise ValueError("episode_horizon must be a positive number of actions.")
    episode_horizon = int(episode_horizon)
    if goal_tolerance is not None and not 0 < goal_tolerance < np.inf:
        raise ValueError("Goal tolerance must be a positive finite distance in metres.")
    renderer = "OpenGL" if render_mode == "human" else "Tiny"
    base = gym.make(env_id, max_episode_steps=episode_horizon, render_mode=render_mode, renderer=renderer)
    if goal_tolerance is not None:
        task = base.unwrapped.task
        # Scene.reset skips solved starts. A tolerance in centimetres entered
        # as metres could otherwise make every possible reset already solved.
        separation = np.maximum(task.goal_range_high - task.obj_range_low,
                                task.obj_range_high - task.goal_range_low)
        if goal_tolerance >= np.linalg.norm(separation):
            base.close()
            raise ValueError("Goal tolerance covers every possible reset. Use metres, e.g. 0.01 for 1 cm.")
        task.distance_threshold = float(goal_tolerance)
    env = ObjectSizeObservation(base, episode_horizon)
    if native and not observe_holding:
        return env
    return ContactTask(env, weights=weights, dense=env_id == "PandaPickAndPlaceDense-v3", observe_only=native,
                       release_penalty_mode=release_penalty_mode)
