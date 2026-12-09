"""Optional geometric inputs appended directly to the Panda actor's output head."""

import numpy as np
from scipy.spatial.transform import Rotation


HEAD_GEOMETRY_DIMS = {"none": 0, "position": 6, "orientation": 6, "both": 12}
POSITION_UNIT_METERS = 0.20


def relative_head_features(obs, mode):
    """Encode world-frame offsets, followed by the box's first two axes in the wrist frame."""
    if mode not in HEAD_GEOMETRY_DIMS:
        raise ValueError(f"Unknown action-head geometry: {mode}")
    if mode == "none":
        return np.empty(0, dtype=np.float32)

    robot = obs["observation"]
    parts = []
    if mode in ("position", "both"):
        # The arm also executes XYZ commands in world coordinates.
        box = obs["achieved_goal"]
        parts.extend(((box - robot[:3]) / POSITION_UNIT_METERS,
                      (obs["desired_goal"] - box) / POSITION_UNIT_METERS))
    if mode in ("orientation", "both"):
        wrist = Rotation.from_quat(obs["gripper_quat"])
        box_rotation = Rotation.from_euler("xyz", robot[10:13])
        relative = wrist.inv() * box_rotation
        # Two orthonormal columns avoid quaternion sign flips and Euler angle wraps.
        parts.append(relative.as_matrix()[:, :2].T.reshape(6))
    return np.concatenate(parts).astype(np.float32, copy=False)
