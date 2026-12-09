"""Sample open, reachable pregrasps and verify closure in a separate Panda simulation."""

from contextlib import closing

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .action_bounds import MAX_APERTURE, WORKSPACE_HIGH, WORKSPACE_LOW, bounds_numpy
    from .object_observation import make_env
else:
    from action_bounds import MAX_APERTURE, WORKSPACE_HIGH, WORKSPACE_LOW, bounds_numpy
    from object_observation import make_env


_ATTEMPTS = 6
_DOWNWARD = Rotation.from_quat([1., 0., 0., 0.])


def _install_pose(env, angles, box_quat):
    env.robot.set_joint_angles(angles)
    env.robot.control_joints(target_angles=angles)
    center, _ = env.client.getBasePositionAndOrientation(env.box_id)
    env.client.resetBasePositionAndOrientation(env.box_id, center, box_quat)
    env.client.getLinkState(env.robot_id, env.robot.ee_link, computeForwardKinematics=True)
    return env._with_holding(env.env.observation(env.unwrapped._get_obs()))


def _open_pose(env, obs, rng):
    size = obs["object_size"]
    # Sample offsets along the fingers, across the closing axis, and in height.
    offset = rng.uniform([-.32, -.08, -.15], [.32, .08, .42]) * size
    center = obs["achieved_goal"] + offset
    if np.any(center < WORKSPACE_LOW) or np.any(center > WORKSPACE_HIGH):
        return None
    # The arm has a downward fixed-orientation controller. Small wrist yaw and
    # four equivalent box faces give different legal pinches with its native actions.
    wrist_yaw = rng.uniform(-12., 12.)
    wrist = Rotation.from_euler("z", wrist_yaw, degrees=True) * _DOWNWARD
    face_yaw = wrist_yaw + 90 * rng.integers(4) + rng.uniform(-7., 7.)
    box_quat = Rotation.from_euler("z", face_yaw, degrees=True).as_quat()
    arm = env.client.calculateInverseKinematics(env.robot_id, env.robot.ee_link, center, wrist.as_quat(),
                                               maxNumIterations=160, residualThreshold=1e-5)[:7]
    limits = [env.client.getJointInfo(env.robot_id, i)[8:10] for i in range(7)]
    if any(not low <= angle <= high for angle, (low, high) in zip(arm, limits)):
        return None
    return np.r_[arm, MAX_APERTURE / 2, MAX_APERTURE / 2], box_quat


def _can_grasp_and_lift(env, obs):
    table = env.sim._bodies_idx["table"]
    if (env.client.getClosestPoints(env.robot_id, env.box_id, distance=0.)
            or any(p[3] >= 0 for p in env.client.getClosestPoints(env.robot_id, table, distance=0.))):
        return False
    low, _ = bounds_numpy(obs["observation"][:3], obs["observation"][6])
    command = np.array([0., 0., 0., low[-1]], dtype=np.float32)
    held, _, terminated, truncated, info = env.step(command)
    if not (info["grasp_event"] and held["holding"][0]) or info["collision"] or terminated or truncated:
        return False
    for _ in range(3):
        low, high = bounds_numpy(held["observation"][:3], held["observation"][6])
        command = np.array([0., 0., min(.5, high[2]), low[-1]], dtype=np.float32)
        held, _, terminated, truncated, info = env.step(command)
        if info["collision"] or not held["holding"][0]:
            return False
        if held["achieved_goal"][2] - obs["achieved_goal"][2] >= .02 or info["place_event"]:
            return True
        if terminated or truncated:
            break
    return False


def try_aligned_start(env, natural_obs, seed):
    """Return (initial observation, aligned). The live policy clock stays at zero."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xA119]))
    with closing(make_env()) as probe:
        for _ in range(_ATTEMPTS):
            probe_obs, _ = probe.reset(seed=seed)
            pose = _open_pose(probe, probe_obs, rng)
            if pose is None:
                continue
            probe_obs = _install_pose(probe, *pose)
            if _can_grasp_and_lift(probe, probe_obs):
                return _install_pose(env, *pose), True
    return natural_obs, False
