"""Tabletop approach guidance and historical demonstration controllers."""

import numpy as np
from scipy.spatial.transform import Rotation

from goal_relabel_trial.action_bounds import GRIPPER_STEP_METERS, bounds_numpy
from goal_relabel_trial.reward_rules import grasp_alignment
from optimized.teacher import Teacher


DEFAULT_RLFD_OPEN_RADIUS = 0.12  # Wrist-to-cube distance in metres.
APPROACH_OPEN_TARGET = 0.078  # Total jaw aperture in metres, 2 mm below the mechanical stop.
APPROACH_MIN_OPEN = 0.075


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


def ready_for_handoff(obs, *, require_open=False):
    """Check alignment and, for open-jaw approaches, the measured aperture."""
    robot = obs["observation"]
    if obs["holding"][0] or not _PICK.phase(obs) or (require_open and robot[6] < APPROACH_MIN_OPEN):
        return False
    centered, _ = grasp_alignment(robot[:3], obs["gripper_quat"], robot[6], obs["achieved_goal"],
                                  Rotation.from_euler("xyz", robot[10:13]), obs["object_size"])
    return centered


def scripted_approach_action(obs, policy_action, *, force_open=False):
    """Guide XYZ and optionally open the fingers while the wrist is still moving."""
    robot = obs["observation"]
    low, high = bounds_numpy(robot[:3], robot[6])
    action = policy_action.copy()
    xyz = 0. if _PICK.phase(obs) else _PICK.act(obs)[:3]
    action[:3] = np.clip(xyz, low[:3], high[:3])
    if force_open:
        # Never turn a slight joint overtravel into a closing command.
        action[3] = max(0., high[3])
    return action


def legacy_open_approach_action(obs):
    """Reproduce the scripted opening sequence when resuming an old run."""
    robot = obs["observation"]
    low, high = bounds_numpy(robot[:3], robot[6])
    command = np.zeros(4, dtype=np.float32)
    if robot[6] >= APPROACH_MIN_OPEN and not _PICK.phase(obs):
        command[:3] = _PICK.act(obs)[:3]
    command[:3] = np.clip(command[:3], low[:3], high[:3])
    # An already open gripper (even a slightly overtravelled joint reading)
    # gets a neutral command. Only the subsequent policy can command closure.
    command[3] = np.clip((APPROACH_OPEN_TARGET - robot[6]) / GRIPPER_STEP_METERS, 0., 1.)
    return command
