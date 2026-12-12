"""Reward and contact semantics shared by native simulation and relabelled transitions."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class RewardWeights:
    arm: float = 0.5
    gripper: float = 0.1
    time: float = 0.25
    collision: float = 0.0
    grasp: float = 10.0
    place: float = 20.0
    distance: float = 1.0
    timeout: float = 20.0
    drop: float | None = 15.0  # None selects the reward semantics of older checkpoints.
    pick_collision: float = 5.0

    def __post_init__(self):
        if any(not math.isfinite(val) or val < 0 for key, val in vars(self).items()
               if key != "drop" or val is not None):
            raise ValueError("Reward weights must be finite and nonnegative.")
        if self.drop is not None and (self.drop <= self.grasp or self.place <= self.grasp):
            raise ValueError("The drop penalty and place bonus must each exceed the grasp bonus.")


DEFAULT_WEIGHTS = RewardWeights()
# The saved reward mode also selects the matching grasp detector for checkpoint replay.
GRIPPER_ACTIONS = "gripper_actions"
DEFAULT_RELEASE_PENALTY_MODE = GRIPPER_ACTIONS
OFF_TARGET_RELEASE = "off_target_release"
LEGACY_RELEASE_PENALTY_MODE = "fall"
FINGERS = frozenset((9, 10))
_FACE_COS = math.cos(math.radians(15))
_PAD_COS = math.cos(math.radians(35))


def reward_costs(action, dt, weights=DEFAULT_WEIGHTS):
    """Cost of the executed, normalized command held for dt seconds."""
    if not math.isfinite(dt) or dt < 0:
        raise ValueError("Duration must be finite and nonnegative.")
    a = np.asarray(action)
    if a.shape != (4,):
        raise ValueError("Expected three arm commands and one gripper command.")
    grip = abs(float(a[3])) if weights.drop is not None else float(a[3]) ** 2
    return (weights.arm * dt * float(a[:3] @ a[:3]),
            weights.gripper * dt * grip,
            weights.time * dt)


def reward_for_step(action, dt, *, collision=False, pick_collision=False, grasp=False, dropped=False, placed=False, timeout=False,
                    distance=None, weights=DEFAULT_WEIGHTS):
    """Settle one step. A last-step grasp still earns its bonus on an unfinished task."""
    reward = -sum(reward_costs(action, dt, weights))
    if distance is not None:
        reward -= weights.distance * dt * float(distance)
    if dropped and weights.drop is not None:
        reward -= weights.drop * dropped
    if collision:
        # A prohibited contact invalidates successes on this action. The task
        # deadline still applies even when the last action also made contact.
        return reward - weights.collision - weights.pick_collision * pick_collision - weights.timeout * timeout
    reward += weights.grasp * grasp
    if placed:
        return reward + weights.place
    return reward - weights.timeout * timeout


def _rotation(value):
    return value if isinstance(value, Rotation) else Rotation.from_quat(value)


def grasp_alignment(hand_position, hand_quat, aperture, cube_position, cube_rotation, object_size):
    """Whether a side-face pinch is centered and the observed opening can hold the box."""
    world_hand = _rotation(hand_quat)
    hand_box = world_hand.inv() * _rotation(cube_rotation)
    offset = world_hand.inv().apply(np.subtract(cube_position, hand_position))
    axes = hand_box.as_matrix()
    extent = np.abs(axes) @ np.asarray(object_size)  # full lengths projected onto hand axes
    face_aligned = np.max(np.abs(axes[1, :2])) >= _FACE_COS
    centered = (face_aligned
                and abs(offset[0]) <= 0.40 * extent[0]
                and abs(offset[1]) <= min(0.008, 0.20 * extent[1])
                and abs(offset[2]) <= 0.50 * extent[2])
    # Rounded Panda fingertips and compliance allow a small difference between
    # joint aperture and the mathematical face-to-face width at first contact.
    width_matches = abs(float(aperture) - extent[1]) <= min(0.008, 0.20 * extent[1])
    return bool(centered), bool(width_matches)


def inner_pad_links(contacts, hand_quat):
    """Links whose touching normals all point from the box toward the jaw's inner face."""
    jaw_axis = _rotation(hand_quat).apply((0, 1, 0))
    touching, outside = set(), set()
    for point in contacts:
        link = point[3]
        if link not in FINGERS or point[8] > 0:
            continue
        touching.add(link)
        normal = np.dot(point[7], jaw_axis)
        if (normal if link == 9 else -normal) < _PAD_COS:
            outside.add(link)
    return frozenset(touching - outside)


def classify_contact(links, *, pad_links, closing, holding, aligned, width_matches,
                     loaded_links=(), require_alignment=True):
    """Classify an actual hand/box intersection; empty space is always traversable."""
    if not links:
        return "clear"
    if 8 in links or not set(links).issubset(pad_links):
        return "collision"
    # Link 11 is centered on the *nominal* symmetric jaws. Loaded real
    # fingers can deflect independently during transport. Opposing pad
    # forces still confirm the original pinch at an off-center wrist pose.
    bilateral = FINGERS.issubset(links) and FINGERS.issubset(loaded_links)
    if holding and (not require_alignment or aligned or bilateral):
        return "held"
    if not closing or (require_alignment and not aligned):
        return "collision"
    if width_matches and bilateral:
        return "grasp"
    # The first pad can touch a few substeps before the opposing pad during a pinch.
    return "closing"
