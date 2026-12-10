"""Detect repeated end-effector backtracking in a DDPG pick prefix."""

import math
from numbers import Integral

import numpy as np


DEFAULT_JITTER_WINDOW_STEPS = 12
DEFAULT_JITTER_MIN_EXCURSION = 0.003  # metres between effective motion samples
DEFAULT_JITTER_MAX_NET_RATIO = 0.4


def has_pick_jitter(positions, *, window_steps=DEFAULT_JITTER_WINDOW_STEPS,
                    min_excursion=DEFAULT_JITTER_MIN_EXCURSION, max_net_ratio=DEFAULT_JITTER_MAX_NET_RATIO):
    """Look for two reversals along a common direction with little net travel inside a control-step window."""
    if isinstance(window_steps, bool) or not isinstance(window_steps, Integral) or window_steps < 3:
        raise ValueError("The jitter window must contain at least three control steps.")
    if not math.isfinite(min_excursion) or min_excursion <= 0 or not 0 <= max_net_ratio <= 1:
        raise ValueError("Use a positive finite excursion in metres and a net-to-travel ratio in [0, 1].")
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite end-effector positions with shape (frames, 3).")

    for start in range(len(points) - 3):
        origin = anchor = points[start]
        previous_direction = last_turn_incoming = None
        doubled_back = False
        travel = 0.
        for point in points[start + 1:start + window_steps + 1]:
            delta = point - anchor
            length = math.sqrt(delta @ delta)
            if length < min_excursion:
                # Keep the anchor fixed so a series of small physical movements can accumulate.
                continue
            travel += length
            direction = delta / length
            if previous_direction is not None and previous_direction @ direction <= -0.5:
                # A >=120-degree turn followed by a turn back toward the original heading.
                if last_turn_incoming is not None and last_turn_incoming @ direction >= 0.5:
                    doubled_back = True
                last_turn_incoming = previous_direction
            if doubled_back:
                net = point - origin
                if net @ net <= (max_net_ratio * travel) ** 2:
                    return True
            anchor = point
            previous_direction = direction
    return False
