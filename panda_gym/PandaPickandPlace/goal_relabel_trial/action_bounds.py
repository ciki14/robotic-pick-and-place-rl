"""Normalized Panda commands that target the pick-and-place workspace and jaw travel."""

from functools import lru_cache

import numpy as np
import torch


# World-frame link-11 target limits (metres), with clearance around the sampled
# boxes and goals. The far upper corner is reachable with the fixed downward wrist.
WORKSPACE_LOW = (-0.20, -0.18, 0.01)
WORKSPACE_HIGH = (0.16, 0.18, 0.27)
ARM_STEP_METERS = 0.05
GRIPPER_STEP_METERS = 0.20
MAX_APERTURE = 0.08
OBSERVATION_SCALE = 0.1
HER_BOUND_ROUNDOFF = 1e-6  # normalized action units after float32 observation encoding

_LOW = np.array((*WORKSPACE_LOW, 0.0), dtype=np.float32)
_HIGH = np.array((*WORKSPACE_HIGH, MAX_APERTURE), dtype=np.float32)
_STEP = np.array((ARM_STEP_METERS,) * 3 + (GRIPPER_STEP_METERS,), dtype=np.float32)


def bounds_numpy(hand, width):
    """Bounds at the observed world XYZ and total finger opening, both in metres."""
    hand = np.asarray(hand, dtype=np.float32)
    width = np.broadcast_to(np.asarray(width, dtype=np.float32), hand.shape[:-1])
    position = np.concatenate((hand, width[..., None]), axis=-1)
    return np.clip((_LOW - position) / _STEP, -1, 1), np.clip((_HIGH - position) / _STEP, -1, 1)


@lru_cache(maxsize=16)
def _tensor_limits(device, dtype):
    return tuple(torch.as_tensor(a, device=device, dtype=dtype) * OBSERVATION_SCALE for a in (_LOW, _HIGH, _STEP))


def action_bounds(encoded_states):
    """Batched bounds on the policy device. An outlying axis recovers by at most one native step."""
    low, high, step = _tensor_limits(encoded_states.device, encoded_states.dtype)
    # Subtract at the observation scale so an encoded fully open jaw has an exact zero upper command.
    position = torch.cat((encoded_states[..., :3], encoded_states[..., 6:7]), dim=-1)
    return ((low - position) / step).clamp(-1, 1), ((high - position) / step).clamp(-1, 1)
