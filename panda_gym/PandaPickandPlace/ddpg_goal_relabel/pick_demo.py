"""Scripted tabletop approaches for the real DDPG demonstration collector."""

import numpy as np

from goal_relabel_trial.action_bounds import bounds_numpy
from optimized.teacher import Teacher


class _TabletopPick(Teacher):
    """Use the teacher's open-jaw approach and close only after centering."""

    def phase(self, obs):
        offset = obs["achieved_goal"] - obs["observation"][:3]
        # A partial closure alone cannot certify a grasp. The collector hands
        # off on ContactTask's physical grasp event, so never request transport.
        return int(np.linalg.norm(offset[:2]) <= 0.004 and abs(offset[2]) < 0.009)


_PICK = _TabletopPick()


def scripted_pick_action(obs):
    """Return one executable pick command from the current physical observation."""
    robot = obs["observation"]
    low, high = bounds_numpy(robot[:3], robot[6])
    return np.clip(_PICK.act(obs), low, high)
