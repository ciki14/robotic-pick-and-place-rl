"""Counterfactual grasp and place transitions for PandaPickAndPlace-v3.

The inputs are complete natural episodes of (obs, action, next_obs). Each
accepted counterfactual trajectory supplies its own actions, rewards, and
terminal events from the approach through any verified grasp and transport.
"""

from dataclasses import dataclass
from itertools import zip_longest
from operator import index

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .action_bounds import HER_BOUND_ROUNDOFF, bounds_numpy
    from .episode_clock import DEFAULT_EPISODE_HORIZON, episode_progress
    from .grasp_clearance import (FINGER_SERVO_RATE, OPEN_WIDTH, first_open_collision_hit,
                                  forbidden_contacts, gripper_target_command, loaded_finger_positions,
                                  open_sweep_is_clear)
    from .reward_rules import DEFAULT_WEIGHTS, classify_contact, grasp_alignment, inner_pad_links, reward_for_step
else:
    from action_bounds import HER_BOUND_ROUNDOFF, bounds_numpy
    from episode_clock import DEFAULT_EPISODE_HORIZON, episode_progress
    from grasp_clearance import (FINGER_SERVO_RATE, OPEN_WIDTH, first_open_collision_hit,
                                 forbidden_contacts, gripper_target_command, loaded_finger_positions,
                                 open_sweep_is_clear)
    from reward_rules import DEFAULT_WEIGHTS, classify_contact, grasp_alignment, inner_pad_links, reward_for_step


HER_OBJECT_START = "tabletop_or_airborne"
GOAL_RADIUS = 0.05
MAX_ANCHOR_HEIGHT = 0.07  # maximum wrist height above the resting center for tabletop relabelling
GOAL_HEIGHT_RANGE = 0.20  # native goal range above the resting box center
SPAWN_HALF_SIDE = 0.15
MIN_RELABEL_XY = 0.02  # metres, for wrist translation, initial box and desired goal
MAX_WRIST_SHIFT_PER_AXIS = 0.05  # retain nearby arm configurations in the task footprint
MAX_CLOSING_AXIS_TILT = np.deg2rad(5.0)
MIN_SOURCE_FINGER_TRAVEL = 1e-6  # metres; ignore joint jitter at the mechanical stop


@dataclass
class SyntheticTransition:
    mode: str
    obs: dict
    action: np.ndarray
    next_obs: dict
    reward: float
    terminated: bool
    event: str  # move, grasp, place, collision, or timeout
    elapsed_s: float
    episode_step: int  # one-based action number on the counterfactual episode clock
    timed_out: bool
    starts_trajectory: bool = False
    collision_phase: str | None = None


def _transition(obs, action, next_obs, event, elapsed_s, reward_type, weights, step, horizon, *, bounded_actions=False):
    if bounded_actions and action[3] != 0:
        action = _action(action, gripper_target_command(obs["observation"][6], opening=action[3] > 0))
    mode = "place" if obs["holding"][0] else "grasp"
    timed_out = step == horizon and event != "place"
    if timed_out and event == "move":
        event = "timeout"
    distance = None
    if reward_type == "dense":
        target = next_obs["observation"][:3] if mode == "grasp" else next_obs["desired_goal"]
        distance = float(np.linalg.norm(next_obs["achieved_goal"] - target))
    reward = reward_for_step(action, elapsed_s, grasp=event == "grasp", placed=event == "place",
                             timeout=timed_out, distance=distance, weights=weights)
    return SyntheticTransition(mode, obs, action, next_obs, reward, event != "move", event,
                               elapsed_s, step, timed_out)


def _duration(next_obs, dt):
    elapsed = float(next_obs.get("_step_duration", dt))
    if not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Measured transition duration must be finite and nonnegative.")
    return elapsed


def _contact(hand, quat, aperture, cube, cube_rotation, size, *, holding):
    contacts = forbidden_contacts(hand, quat, aperture, cube, cube_rotation, size)
    links = {int(point[3]) for point in contacts}
    pads = inner_pad_links(contacts, quat)
    aligned, width_matches = grasp_alignment(hand, quat, np.sum(aperture), cube, cube_rotation, size)
    # Counterfactual contact has no force measurement. Geometric contact of
    # both inner pads proxies loaded pads only for the synthetic subtask.
    return classify_contact(links, pad_links=pads, closing=True, holding=holding,
                            aligned=aligned, width_matches=width_matches, loaded_links=pads)


def _close(hand, quat, cube, rotation, size, start_width, dt):
    """Scan only widths reachable by one stationary close command, in time order."""
    end_width = start_width * np.exp(FINGER_SERVO_RATE * dt)
    samples = int(np.ceil((start_width - end_width) / .001)) + 1
    for width in np.linspace(start_width, end_width, samples):
        contact = _contact(hand, quat, width, cube, rotation, size, holding=False)
        if contact in ("collision", "grasp"):
            if width <= end_width and end_width < start_width:
                return contact, width, 1.0
            fraction = np.log(width / start_width) / (FINGER_SERVO_RATE * dt) if width < start_width else 0.0
            return contact, width, float(np.clip(fraction, 0, 1))
    return "clear", end_width, 1.0


def _action(raw, fingers):
    action = np.array(raw, dtype=np.float32, copy=True)
    action[3] = fingers
    return action


def _frame(raw, hand, cube, goal, cube_rotation, width, *, hand_rotation=None,
           hand_velocity=None, angular_velocity=None, holding=False):
    robot = raw["observation"].copy()
    robot[:3] = hand
    robot[6] = width
    robot[7:10] = cube
    robot[10:13] = cube_rotation.as_euler("xyz")
    if hand_velocity is not None:
        robot[3:6] = hand_velocity
    robot[13:19] = 0
    if angular_velocity is not None:
        robot[13:16] = robot[3:6] + np.cross(angular_velocity, cube - hand)
        robot[16:19] = angular_velocity
    return {
        "observation": robot,
        "achieved_goal": np.array(cube, dtype=np.float32, copy=True),
        "desired_goal": np.array(goal, dtype=np.float32, copy=True),
        "object_size": raw["object_size"].copy(),
        "holding": np.array([holding], dtype=np.int8),
        "gripper_quat": (raw["gripper_quat"].copy() if hand_rotation is None
                         else hand_rotation.as_quat()),
    }


def _source_closed_below_box(step):
    """Test the recorded gripper motion against the original box pose before relabelling."""
    obs, action, next_obs = step
    before = obs["observation"][6]
    after = next_obs["observation"][6]
    if not (action[3] < 0 and np.isfinite(before) and np.isfinite(after)):
        return False
    # Solver overshoot below zero (or above full aperture) is not finger travel.
    before = np.clip(before, 0.0, OPEN_WIDTH)
    after = np.clip(after, 0.0, OPEN_WIDTH)
    if before - after <= MIN_SOURCE_FINGER_TRAVEL:
        return False
    jaw_axis = Rotation.from_quat(next_obs["gripper_quat"]).apply([0, 1, 0])
    box_rotation = Rotation.from_euler("xyz", next_obs["observation"][10:13])
    thickness = np.dot(next_obs["object_size"], np.abs(box_rotation.inv().apply(jaw_axis)))
    # Compare in the native observation precision so a face-aligned equal width
    # cannot qualify solely through roundoff in the rotation.
    return np.float32(after) < np.float32(thickness)


def _eligible(step, table_z, *, airborne=False):
    obs, _, next_obs = step
    hand = next_obs["observation"][:3]
    if np.max(np.abs(hand[:2])) > SPAWN_HALF_SIDE:
        return False
    if airborne:
        if not table_z + 1e-5 < hand[2] <= table_z + GOAL_HEIGHT_RANGE:
            return False
    else:
        if not table_z - 0.01 <= hand[2] <= table_z + MAX_ANCHOR_HEIGHT:
            return False
        aligned_z = np.clip(hand[2], table_z, table_z + 0.006)
        if obs["observation"][2] + aligned_z - hand[2] < table_z - 0.008:
            return False
    closing_axis = Rotation.from_quat(next_obs["gripper_quat"]).apply([0, 1, 0])
    return abs(closing_axis[2]) <= np.sin(MAX_CLOSING_AXIS_TILT)


def _grasp_candidates(episode, table_z, rng, allow_airborne):
    closes = [i for i, step in enumerate(episode) if _source_closed_below_box(step)]
    table = rng.permutation([i for i in closes if _eligible(episode[i], table_z)])
    air = ()
    if allow_airborne:
        air = rng.permutation([i for i in closes if _eligible(episode[i], table_z, airborne=True)])
    # Give both heights a chance within the same per-episode grasp budget.
    for table_step, air_step in zip_longest(table, air):
        if table_step is not None:
            yield int(table_step), table_z
        if air_step is not None:
            yield int(air_step), float(episode[air_step][2]["observation"][2])


def _relocation(rng, wrist_path_xy, cube_xy, source_boxes_xy):
    """Translate the whole approach horizontally and keep it inside the task footprint."""
    footprint = np.vstack((wrist_path_xy, cube_xy))
    low = np.maximum(-SPAWN_HALF_SIDE - footprint.min(axis=0), -MAX_WRIST_SHIFT_PER_AXIS)
    high = np.minimum(SPAWN_HALF_SIDE - footprint.max(axis=0), MAX_WRIST_SHIFT_PER_AXIS)
    if np.any(low > high):
        return None
    for shift in rng.uniform(low, high, size=(24, 2)):
        if (np.linalg.norm(shift) >= MIN_RELABEL_XY
                and np.all(np.linalg.norm(cube_xy + shift - source_boxes_xy, axis=1) >= MIN_RELABEL_XY)):
            return shift
    return None


def _sample_unreached_goal(rng, table_z, source_goal, cube, path=()):
    """Sample a new native-range target for a failed or incomplete candidate."""
    positions = np.array([cube, *(state["achieved_goal"] for _, state, _ in path)])
    for _ in range(24):
        goal = rng.uniform((-SPAWN_HALF_SIDE, -SPAWN_HALF_SIDE, table_z),
                           (SPAWN_HALF_SIDE, SPAWN_HALF_SIDE, table_z + GOAL_HEIGHT_RANGE))
        if rng.random() < 0.3:  # PandaPickAndPlace samples 30% of its goals on the table.
            goal[2] = table_z
        if (np.linalg.norm(goal[:2] - source_goal[:2]) >= MIN_RELABEL_XY
                and np.all(np.linalg.norm(positions - goal, axis=1) > GOAL_RADIUS)):
            return goal.astype(np.float32)
    return None


def _carry_path(episode, anchor, hand, hand_rotation, cube, cube_rotation, table_z,
                object_size, budget, rng, dt, reaches_deadline=False):
    """Rebase a measured gripper trajectory and transport the cube rigidly with it."""
    if not budget:
        return [], None
    fallback = []
    source_goal = episode[anchor][2]["desired_goal"]
    starts = [anchor + 1, *rng.permutation(len(episode))[:12]]
    for start in dict.fromkeys(starts):
        if start >= len(episode):
            continue
        source = episode[start][0]
        origin = source["observation"][:3]
        rebase = hand_rotation * Rotation.from_quat(source["gripper_quat"]).inv()
        offset_in_hand = hand_rotation.inv().apply(cube - hand)
        cube_in_hand = hand_rotation.inv() * cube_rotation
        previous_rotation = cube_rotation
        path, target_indices = [], []
        for _, action, next_obs in episode[start:start + budget]:
            next_hand = hand + rebase.apply(next_obs["observation"][:3] - origin)
            next_hand_rotation = rebase * Rotation.from_quat(next_obs["gripper_quat"])
            position = next_hand + next_hand_rotation.apply(offset_in_hand)
            rotation = next_hand_rotation * cube_in_hand
            z_extent = 0.5 * np.dot(object_size, np.abs(rotation.as_matrix()[2]))
            if (np.max(np.abs(next_hand[:2])) > SPAWN_HALF_SIDE or np.max(np.abs(position[:2])) > SPAWN_HALF_SIDE
                    or position[2] - z_extent < table_z - object_size[2] / 2 - 1e-5):
                break
            arm_action = rebase.apply(action[:3])
            if np.max(np.abs(arm_action)) > 1.0 + 1e-6:
                break
            command = _action(action, -1.0)
            command[:3] = np.clip(arm_action, -1.0, 1.0)
            elapsed = _duration(next_obs, dt)
            if elapsed == 0:
                break
            omega = (rotation * previous_rotation.inv()).as_rotvec() / elapsed
            # Fill the buffered frame with its measured width and chosen goal only after load verification.
            state = _frame(next_obs, next_hand, position, cube, rotation,
                           0.0, hand_rotation=next_hand_rotation,
                           hand_velocity=rebase.apply(next_obs["observation"][3:6]),
                           angular_velocity=omega)
            path.append((command, state, elapsed))
            previous_rotation = rotation
            if (position[2] <= table_z + GOAL_HEIGHT_RANGE and np.linalg.norm(position - cube) > GOAL_RADIUS + 0.005
                    and np.linalg.norm(position[:2] - source_goal[:2]) >= MIN_RELABEL_XY):
                target_indices.append(len(path) - 1)
        if target_indices:
            # A measurable rise provides examples of transport off the tabletop.
            elevated = [i for i in target_indices if path[i][1]["achieved_goal"][2] >= table_z + 0.02]
            last = int(rng.choice(elevated or target_indices))
            goal = path[last][1]["achieved_goal"].copy()
            first_hit = next(i for i, (_, state, _) in enumerate(path)
                             if np.linalg.norm(state["achieved_goal"] - goal) < GOAL_RADIUS)
            return path[:first_hit + 1], goal
        # A physically supported carry that uses all remaining episode actions
        # may time out on an independently sampled, unreached goal.
        if reaches_deadline and len(path) == budget and not fallback:
            fallback = path
    return fallback, None


def _open_prefix(episode, positions, durations, first, stop, cube, goal, rotation, reward_type, weights, horizon):
    """Replay the source arm commands with stationary, fully open jaws."""
    for j in range(first, stop):
        start, action, end = episode[j]
        pre = _frame(start, positions[j], cube, goal, rotation, OPEN_WIDTH)
        velocity = np.zeros(3) if j + 1 == stop else None
        post = _frame(end, positions[j + 1], cube, goal, rotation, OPEN_WIDTH, hand_velocity=velocity)
        yield _transition(pre, _action(action, 0.0), post, "move", durations[j], reward_type, weights, j + 1, horizon)


def generate(episode, rng, *, max_grasps=2, max_place_steps=8, max_approach_steps=None,
             max_collisions=1, dt=0.04, reward_type="sparse", weights=DEFAULT_WEIGHTS,
             episode_horizon=None, episode_start_step=0, allow_airborne=True, diagnostics=None, bounded_actions=False,
             reject_pick_prefix=None):
    """Generate whole, collision-free trajectories that reach a verified grasp.

    Only a recorded close that actually narrows the jaws below the original
    box thickness along the measured closing axis may anchor a relabelled path.
    Within the native spawn footprint, sample tabletop boxes and boxes suspended
    at an observed wrist height in the native goal range. The suspended box
    stays fixed before closure and the source wrist keeps its real height.
    All candidates use a translated wrist path and a new box on the jaw
    midplane. Tabletop grasps can also translate the wrist vertically. Each
    frame supplies the measured world-from-gripper xyzw quaternion and the
    object's three full local side lengths in metres. The counterfactual starts
    with both fingers fully open. Every approach step holds that aperture with
    zero gripper command. Its sweep must be clear before the separate close.
    The jaw axis must be within
    five degrees of horizontal.
    Loaded finger joints verify the grasp and carry. From the successful close
    onward, the observation records the sum of the two loaded finger joints and
    every carry action keeps the full-close command.
    Borrowed trajectories rotate their arm actions and velocities into the grasp
    frame. Transport ends at the first 5 cm hit or the path budget. A forbidden
    contact or unverified segment discards the entire attempted trajectory.
    With bounded_actions, each closing command targets zero opening from the
    observed aperture. Relocated arm commands must remain executable.
    diagnostics optionally accumulates rejected candidate counts by reason.
    If supplied, reject_pick_prefix checks the measured XYZ positions from
    reset through the pre-close pose of each physically verified candidate.
    max_collisions is accepted for backward compatibility.
    episode_start_step counts actions already used at handoff. A finite
    episode_horizon is the remaining action budget. Without a deadline,
    progress uses the standard Panda episode length. Open alignment, stationary
    closure and each borrowed carry action consume one step. The approach
    starts at handoff and includes detours,
    pauses and failed approaches. An explicit max_approach_steps can limit
    the saved prefix to its last N actions for comparisons with shorter windows.
    """
    if max_approach_steps is not None:
        max_approach_steps = index(max_approach_steps)
    if min(max_grasps, max_place_steps, max_collisions) < 0 or (
            max_approach_steps is not None and max_approach_steps < 0):
        raise ValueError("Synthetic sample budgets must be nonnegative.")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be the positive duration of one environment step.")
    if reward_type not in ("sparse", "dense"):
        raise ValueError("reward_type must be sparse or dense.")
    if isinstance(episode_start_step, (bool, np.bool_)) or index(episode_start_step) < 0:
        raise ValueError("episode_start_step must be a nonnegative number of control steps.")
    episode_start_step = index(episode_start_step)
    if episode_horizon is not None:
        if isinstance(episode_horizon, (bool, np.bool_)) or index(episode_horizon) < 1:
            raise ValueError("episode_horizon must be a positive number of control steps.")
        episode_horizon = index(episode_horizon)
        episode = episode[:episode_horizon]
    if not episode or max_grasps == 0 or max_approach_steps == 0:
        return []
    initial = episode[0][0]
    object_size = np.asarray(initial["object_size"])
    if object_size.shape != (3,) or not np.isfinite(object_size).all() or np.any(object_size <= 0):
        return []
    if any(not np.array_equal(frame["object_size"], object_size)
           for start, _, end in episode for frame in (start, end)):
        return []
    # Tabletop-only relabels always rest on the Panda table at world z=0.
    table_z = float(object_size[2]) / 2
    if allow_airborne:
        initial_rotation = Rotation.from_euler("xyz", initial["observation"][10:13])
        initial_z_extent = 0.5 * np.dot(object_size, np.abs(initial_rotation.as_matrix()[2]))
        table_z = float(initial["achieved_goal"][2] - initial_z_extent + object_size[2] / 2)
    if not np.isfinite(initial["observation"][6]):
        raise ValueError("Measured reset aperture must be finite.")
    durations = np.asarray([_duration(end, dt) for _, _, end in episode])
    frames = [initial, *(step[2] for step in episode)]
    source_boxes_xy = np.array([s["achieved_goal"][:2] for s in frames])
    source_hand = np.array([s["observation"][:3] for s in frames])
    def discard(reason):
        if diagnostics is not None:
            diagnostics[reason] = diagnostics.get(reason, 0) + 1

    result = []
    accepted = 0
    for i, cube_z in _grasp_candidates(episode, table_z, rng, allow_airborne):
        if accepted >= max_grasps:
            break
        landed = episode[i][2]
        raw_hand = landed["observation"][:3]
        hand = raw_hand.copy()
        hand[2] = np.clip(hand[2], cube_z, cube_z + min(0.006, object_size[2] / 4))
        cube = hand.copy()
        cube[:2] += rng.uniform(-0.005, 0.005, size=2)
        # Keep the requested closing line over the face even for small boxes.
        xy_offset = cube[:2] - hand[:2]
        offset_norm = np.linalg.norm(xy_offset)
        max_offset = np.min(object_size[:2]) / 4
        if offset_norm > max_offset:
            cube[:2] = hand[:2] + xy_offset * (max_offset / offset_norm)
        cube[2] = cube_z
        hand_rotation = Rotation.from_quat(landed["gripper_quat"])
        closing_axis = hand_rotation.apply([0, 1, 0])
        # Center the box between the jaws at the selected height.
        xy_axis = closing_axis[:2]
        cube[:2] -= xy_axis * (np.dot(cube - hand, closing_axis) / np.dot(xy_axis, xy_axis))
        translation = _relocation(rng, source_hand[:i + 2, :2], cube[:2], source_boxes_xy)
        if translation is None:
            discard("no_grasp")
            continue
        cube[:2] += translation
        hand[:2] += translation
        axis_yaw = np.arctan2(closing_axis[1], closing_axis[0])
        # Four face normals are equivalent. Choose the closest wrapped source yaw.
        original_yaw = float(landed["observation"][12])
        yaw_delta = (axis_yaw - original_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        rotation = Rotation.from_euler("z", original_yaw + yaw_delta)
        projected_width = float(np.dot(object_size, np.abs(rotation.inv().apply(closing_axis))))
        if projected_width >= OPEN_WIDTH:
            discard("no_grasp")
            continue

        # A single translation throughout the approach preserves the measured
        # arm motion. Reject infeasible earlier poses instead of trimming them.
        positions = source_hand[:i + 2] + (hand - raw_hand)
        positions[-1] = hand
        if bounded_actions:
            low, high = bounds_numpy(positions[:-1], OPEN_WIDTH)
            arm = np.asarray([action[:3] for _, action, _ in episode[:i + 1]])
            if not np.all((low[:, :3] - HER_BOUND_ROUNDOFF <= arm) & (arm <= high[:, :3] + HER_BOUND_ROUNDOFF)):
                discard("action_bounds")
                continue
        quats = np.array([s["gripper_quat"] for s in frames[:i + 2]])
        min_height = table_z - min(0.008, object_size[2] / 2)
        if np.any(positions[:, 2] < min_height):
            discard("no_grasp")
            continue
        if not open_sweep_is_clear(positions, quats, cube, rotation, object_size):
            if diagnostics is not None:
                hit = first_open_collision_hit(positions, quats, cube, rotation, object_size)
                discard("sweep_collision" if hit is not None else "unverified")
            continue
        first = 0 if max_approach_steps is None else max(0, i + 1 - max_approach_steps)
        if np.max(np.linalg.norm(positions[first:] - cube, axis=1)) <= np.linalg.norm(hand - cube) + 1e-4:
            discard("no_grasp")
            continue
        close_step = i + 2
        if episode_horizon is not None and close_step > episode_horizon:
            discard("no_grasp")
            continue
        closing_event, _, _ = _close(hand, quats[-1], cube, rotation, object_size, OPEN_WIDTH, dt)
        if closing_event != "grasp":
            discard("close_collision" if closing_event == "collision" else "no_grasp")
            continue

        path, goal = [], None
        if max_place_steps and close_step != episode_horizon:
            budget = max_place_steps if episode_horizon is None else min(max_place_steps, episode_horizon - close_step)
            path, goal = _carry_path(episode, i, hand, hand_rotation, cube, rotation,
                                     table_z, object_size, budget, rng, dt,
                                     reaches_deadline=(close_step + budget == episode_horizon))
        if bounded_actions:
            # The close stays at hand; each carry command starts at the preceding pose.
            carry_poses = [hand, *(state["observation"][:3] for _, state, _ in path)]
            low, high = bounds_numpy([hand, *carry_poses[:-1]], OPEN_WIDTH)
            arm = np.asarray([[0., 0., 0.], *(command[:3] for command, _, _ in path)])
            if not np.all((low[:, :3] - HER_BOUND_ROUNDOFF <= arm) & (arm <= high[:, :3] + HER_BOUND_ROUNDOFF)):
                discard("action_bounds")
                continue
        durations_to_hold = [dt, *(elapsed for _, _, elapsed in path)]
        failure = {}
        joints = loaded_finger_positions(hand, quats[-1], cube, rotation, object_size,
                                         OPEN_WIDTH, durations_to_hold, failure=failure,
                                         bounded_actions=bounded_actions)
        if len(joints) != len(durations_to_hold):
            discard(failure.get("reason", "unverified"))
            continue

        # The recorded rigid carry and the loaded solver can differ slightly.
        # Check the actual geometry and separate finger widths at every saved pose.
        contact = _contact(hand, quats[-1], joints[0], cube, rotation, object_size, holding=True)
        if contact != "held":
            discard("close_collision" if contact == "collision" else "unverified")
            continue
        for (_, post, _), aperture in zip(path, joints[1:]):
            contact = _contact(post["observation"][:3], post["gripper_quat"], aperture, post["achieved_goal"],
                               Rotation.from_euler("xyz", post["observation"][10:13]), object_size, holding=True)
            if contact != "held":
                break
        if contact != "held":
            discard("carry_collision" if contact == "collision" else "unverified")
            continue

        if goal is None:
            goal = _sample_unreached_goal(rng, table_z, landed["desired_goal"], cube, path)
            if goal is None:
                discard("unverified")
                continue

        if reject_pick_prefix is not None:
            if diagnostics is not None:
                diagnostics["pick_jitter_checked"] = diagnostics.get("pick_jitter_checked", 0) + 1
            if reject_pick_prefix(source_hand[:i + 2]):
                discard("pick_jitter")
                continue

        candidate_start = len(result)
        result.extend(_open_prefix(episode, positions, durations, first, i + 1, cube, goal, rotation,
                                   reward_type, weights, episode_horizon))
        result[candidate_start].starts_trajectory = True
        pre = _frame(landed, hand, cube, goal, rotation, OPEN_WIDTH, hand_velocity=np.zeros(3))
        held = _frame(landed, hand, cube, goal, rotation, joints[0].sum(), hand_velocity=np.zeros(3), holding=True)
        result.append(_transition(pre, np.array([0, 0, 0, -1], dtype=np.float32), held, "grasp", dt,
                                  reward_type, weights, close_step, episode_horizon, bounded_actions=bounded_actions))
        prev = held
        for step, (action, post, elapsed) in enumerate(path, close_step + 1):
            post["desired_goal"] = goal.copy()
            post["holding"][0] = True
            post["observation"][6] = joints[step - close_step].sum()
            event = "place" if np.linalg.norm(post["achieved_goal"] - goal) < GOAL_RADIUS else "move"
            pre = {key: value.copy() for key, value in prev.items()}
            result.append(_transition(pre, action, post, event, elapsed, reward_type, weights, step, episode_horizon,
                                      bounded_actions=bounded_actions))
            if result[-1].terminated:
                break
            prev = post
        accepted += 1
    # The donor frame can be from any source step. Set the observation clock
    # from the recipient action number, including simulated closures and carry steps.
    total_horizon = (DEFAULT_EPISODE_HORIZON if episode_horizon is None
                     else episode_start_step + episode_horizon)
    for transition in result:
        completed = episode_start_step + transition.episode_step
        transition.obs["episode_progress"] = episode_progress(completed - 1, total_horizon)
        transition.next_obs["episode_progress"] = episode_progress(completed, total_horizon)
    return result
