"""Observation-only demonstrations for PandaPickAndPlace-v3 (end-effector control)."""

import numpy as np


def features(obs):
    """Express grasp alignment and goal error in units of one arm command."""
    robot = obs["observation"]
    cube = obs["achieved_goal"]
    to_cube = cube - robot[:3]
    to_goal = obs["desired_goal"] - cube
    return np.concatenate((
        to_cube * 20.0,
        to_goal * 20.0,
        [20.0 * np.linalg.norm(to_cube[:2]), 20.0 * np.linalg.norm(to_goal[:2]),
         20.0 * robot[6], 20.0 * cube[2]],
        cube[:2] * 5.0,
    )).astype(np.float32)


class Teacher:
    """Align open fingers, grasp the cube and carry it towards the goal."""

    def reset(self):
        # The controller infers the grasp from the observed position and finger width.
        pass

    def phase(self, obs):
        """Return 0 for approach, 1 for closing the fingers, or 2 for carrying."""
        robot = obs["observation"]
        gap = robot[:3] - obs["achieved_goal"]
        xy_error = np.linalg.norm(gap[:2])
        if 0.018 < robot[6] < 0.055 and xy_error < 0.036 and abs(gap[2]) < 0.030:
            return 2
        if xy_error < 0.018 and abs(gap[2]) < 0.012:
            return 1
        return 0

    def act(self, obs):
        robot = obs["observation"]
        hand = robot[:3]
        cube = obs["achieved_goal"]
        goal = obs["desired_goal"]
        gap = hand - cube
        xy_error = np.linalg.norm(gap[:2])
        phase = self.phase(obs)
        fingers = 1.0 if phase == 0 else -1.0
        delta = -gap
        if phase == 0:
            clearance = min(0.065, max(0.0, xy_error - 0.006) * 1.5)
            delta[2] += clearance + 0.006
        elif phase == 2:
            delta = goal - cube
            # Raise a low cube before translating to avoid dragging it on the table.
            clearance = min(0.075, np.linalg.norm(delta[:2]) * 0.65)
            delta[2] = max(goal[2], 0.02 + clearance) - cube[2]
            if cube[2] < 0.042 and clearance > 0.035:
                delta[:2] *= 0.12

        return np.clip(np.append(delta * 17.0, fingers), -1.0, 1.0).astype(np.float32)
