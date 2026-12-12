import argparse

import json

import os

import random

import sys

import time

from contextlib import ExitStack, closing

from dataclasses import asdict, fields

from pathlib import Path

from tempfile import mkdtemp

import numpy as np

import torch

from torch import nn

from torch.distributions import Normal

from torch.nn import functional as F

if __package__:
    from .aligned_reset import try_aligned_start
    from .action_bounds import (ARM_STEP_METERS, GRIPPER_STEP_METERS, HER_BOUND_ROUNDOFF, MAX_APERTURE, WORKSPACE_HIGH,
                                WORKSPACE_LOW, action_bounds, bounds_numpy)
    from .episode_clock import DEFAULT_EPISODE_HORIZON, episode_progress
    from .episode_rates import RecentEpisodes, format_prefix, format_recent
    from .relative_geometry import HEAD_GEOMETRY_DIMS, relative_head_features
    from .reward_rules import DEFAULT_RELEASE_PENALTY_MODE, DEFAULT_WEIGHTS, LEGACY_RELEASE_PENALTY_MODE, RewardWeights
    from .synthetic import GOAL_RADIUS, HER_OBJECT_START, generate
    from . import training_resume as resume_io
else:
    from aligned_reset import try_aligned_start
    from action_bounds import (ARM_STEP_METERS, GRIPPER_STEP_METERS, HER_BOUND_ROUNDOFF, MAX_APERTURE, WORKSPACE_HIGH,
                               WORKSPACE_LOW, action_bounds, bounds_numpy)
    from episode_clock import DEFAULT_EPISODE_HORIZON, episode_progress
    from episode_rates import RecentEpisodes, format_prefix, format_recent
    from relative_geometry import HEAD_GEOMETRY_DIMS, relative_head_features
    from reward_rules import DEFAULT_RELEASE_PENALTY_MODE, DEFAULT_WEIGHTS, LEGACY_RELEASE_PENALTY_MODE, RewardWeights
    from synthetic import GOAL_RADIUS, HER_OBJECT_START, generate
    import training_resume as resume_io

HERE = Path(__file__).resolve().parent

MAX_TRAINING_STEPS = 409600  # Total real environment steps when running this file without arguments.

ALIGNED_START_PROBABILITY = 0.5

ALIGNED_START_ANNEAL_EPISODES = 500

HER_MAX_PROBABILITY = 1.0  # Probability of retaining each eligible HER trajectory in the first real episode.

HER_ANNEAL_EPISODES = 500  # Completed real episodes across all workers when the retention probability reaches zero.

LEGACY_STATE_DIM = 24

SIZE_STATE_DIM = 27

CLOCK_STATE_DIM = 28

RELATIVE_STATE_DIM = 33

STATE_DIM = 27

INPUT_LAYOUT = "grasp_bit_size_time"

TASK_POSITION_MULTIPLIER = 50.0  # from 0.1 * metres to units of 0.20 metres

ACTION_DIM = 4

HIDDEN_SIZES = (256, 128, 64)

MIN_STD, MAX_STD = 0.12, 0.70

BOUNDED_HEAD = "bounded_independent"

ARM_INIT_GAIN = 0.01

NEUTRAL_MARGIN = 0.05

BOUNDED_ACTION_SPEC = {
    "distribution": "independent_censored_normal_v1",
    "workspace_low_m": list(WORKSPACE_LOW), "workspace_high_m": list(WORKSPACE_HIGH),
    "aperture_range_m": [0.0, MAX_APERTURE],
    "arm_step_m": ARM_STEP_METERS, "gripper_step_m": GRIPPER_STEP_METERS,
    "initial_arm_mean_gain_multiplier": ARM_INIT_GAIN, "neutral_margin_fraction": NEUTRAL_MARGIN,
}

PICK, PLACE = 0, 1

START_METRICS = tuple(f"{kind}_{metric}" for kind in ("natural", "aligned")
                      for metric in ("steps", "episodes", "reached", "grasps", "places"))

HER_STAGE_DEFINITIONS = {
    "reached": "Wrist within 5 cm of the box at the end of an approach or grasp action.",
    "grasped": "Verified grasp event changing the holding flag from false to true.",
    "lifted": "Held box centre at least 2 cm above its position at grasp.",
    "carried": "Held box centre displaced horizontally by at least 2 cm from its position at grasp.",
    "placed": "Place event with the held box inside the relabelled goal radius.",
}

HER_REJECTION_REASONS = ("sweep_collision", "close_collision", "carry_collision", "no_grasp", "no_candidate",
                         "unverified", "action_bounds")

HER_METRICS = ("her_source_episodes", "her_sources_with_output", "her_sources_without_output", "her_trajectories",
               "her_anneal_skipped_episodes",
               "her_eligible_trajectories", "her_schedule_skipped", "her_replay_quota_skipped",
               "fake_grasp", "fake_place", "fake_grasp_success", "fake_place_success", "fake_timeouts",
               "fake_collisions", "fake_sweep_collisions", "fake_close_collisions", "fake_carry_collisions",
               "her_grasp_without_place", *(f"her_rejected_{reason}" for reason in HER_REJECTION_REASONS),
               *(f"her_ppo_{stage}_trajectories" for stage in HER_STAGE_DEFINITIONS))

class SpatialInputs(nn.Module):
    """Scale absolute coordinates for the MLP while retaining the encoded physical state."""

    def __init__(self, state_dim, mode):
        super().__init__()
        self.mode = mode
        multiplier = None
        if mode == "task":
            multiplier = torch.ones(state_dim)
            for start in (0, 7, 19):  # wrist, box, and independently assigned goal
                multiplier[start:start + 3] = TASK_POSITION_MULTIPLIER
        elif mode != "legacy":
            raise ValueError(f"Unknown spatial scale: {mode}")
        self.register_buffer("multiplier", multiplier, persistent=False)

    def forward(self, state):
        return state if self.multiplier is None else state * self.multiplier

def encode(obs, mode=None, state_dim=None, *, head_geometry="none"):
    """Encode the measured grasp state. Explicit mode arguments reproduce historical checkpoint inputs."""
    if mode is None:
        held = np.asarray(obs["holding"])
        if held.shape != (1,) or held[0] not in (0, 1):
            raise ValueError("holding must contain one Boolean grasp result.")
        if state_dim not in (None, STATE_DIM):
            raise ValueError("The grasp-bit observation requires 27 inputs.")
        physical = 0.1 * np.concatenate((obs["observation"], obs["desired_goal"]))
        original = np.concatenate((physical, held)).astype(np.float32)
    else:
        if head_geometry != "none":
            raise ValueError("Historical observation layouts do not include action-head geometry.")
        state_dim = CLOCK_STATE_DIM if state_dim is None else state_dim
        original = (0.1 * np.concatenate((obs["observation"], obs["desired_goal"],
                                           (mode == PICK, mode == PLACE)))).astype(np.float32)
        if state_dim == LEGACY_STATE_DIM:
            return original
        if state_dim not in (SIZE_STATE_DIM, CLOCK_STATE_DIM, RELATIVE_STATE_DIM):
            raise ValueError(f"Unsupported legacy policy input dimension {state_dim}.")
    size = np.asarray(obs["object_size"], dtype=np.float32)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("object_size must contain three positive, finite side lengths in metres.")
    if mode is not None and state_dim == SIZE_STATE_DIM:
        return np.concatenate((original, size))
    if mode is None or state_dim == CLOCK_STATE_DIM:
        progress = np.asarray(obs["episode_progress"], dtype=np.float32)
        if progress.shape != (1,) or not 0.0 <= progress[0] <= 1.0:
            raise ValueError("episode_progress must contain one finite value between 0 and 1.")
        base = np.concatenate((original, size, progress))
        if head_geometry == "none":
            return base
        return np.concatenate((base, relative_head_features(obs, head_geometry)))
    cube = np.asarray(obs["achieved_goal"], dtype=np.float32)
    to_cube = (cube - obs["observation"][:3]) / ARM_STEP_METERS
    to_goal = (obs["desired_goal"] - cube) / ARM_STEP_METERS
    return np.concatenate((original, size, to_cube, to_goal)).astype(np.float32, copy=False)

def positive_contacts(env):
    robot = env.unwrapped.robot
    sim = robot.sim
    contacts = sim.physics_client.getContactPoints(bodyA=sim._bodies_idx[robot.body_name],
                                                   bodyB=sim._bodies_idx["object"])
    links = {p[3] for p in contacts if p[9] > 0}
    return all(int(link) in links for link in robot.fingers_indices)

def donor_frame(env, obs):
    frame = {key: np.copy(value) for key, value in obs.items()}
    if "gripper_quat" not in frame:
        # Use the same EE pose as the contact classifier and finger geometry verifier.
        pose = env.client.getLinkState(env.robot_id, env.robot.ee_link, computeForwardKinematics=True)
        frame["gripper_quat"] = np.asarray(pose[1], dtype=np.float64)
    return frame

def training_start(args):
    if getattr(args, "aligned_start_probability", 0.0) and args.aligned_start_anneal_episodes:
        return "linearly_annealed_aligned_starts"
    return "natural_reset"

def aligned_probability(completed_episodes, initial_probability, anneal_episodes):
    if anneal_episodes == 0:
        return 0.0
    return initial_probability * max(0.0, 1.0 - completed_episodes / anneal_episodes)

class Scene:
    """One real simulator, with a reproducible stream of initially unsolved goals."""

    def __init__(self, env, seed, stride, *, aligned_start_probability=0.0,
                 aligned_start_anneal_episodes=ALIGNED_START_ANNEAL_EPISODES):
        self.env = env
        self.next_seed = seed
        self.stride = stride
        self.aligned_start_probability = aligned_start_probability
        self.aligned_start_anneal_episodes = aligned_start_anneal_episodes
        self.reset()

    @property
    def mode(self):
        return PLACE if self.obs["holding"][0] else PICK

    def reset(self, completed_episodes=0):
        resume_io.reset_scene_physics(self)
        while True:
            seed = self.next_seed
            self.obs, info = self.env.reset(seed=seed)
            self.next_seed += self.stride
            if not info["native_success"]:
                break
        self.seed = seed
        self.completed_at_reset = completed_episodes
        self.start_probability = aligned_probability(completed_episodes, self.aligned_start_probability,
                                                     self.aligned_start_anneal_episodes)
        # A separate episode-seeded stream keeps the choice independent of action noise and HER.
        self.alignment_requested = self.start_probability > 0 and (
            np.random.default_rng([seed, 73251]).random() < self.start_probability)
        self.start_kind = "natural"
        if self.alignment_requested:
            self.obs, aligned = try_aligned_start(self.env, self.obs, seed)
            if aligned:
                self.start_kind = "aligned"
        self.episode = []
        self.resume_actions = []
        self.episode_start_step = self.env.episode_steps
        self.initial_hand = self.obs["observation"][:3].copy()
        self.initial_hand_quat = self.obs["gripper_quat"].copy()
        self.initial_cube = self.obs["achieved_goal"].copy()
        self.initial_cube_euler = self.obs["observation"][10:13].copy()
        self.initial_goal = self.obs["desired_goal"].copy()
        self.legal_grasp = False
        self.grasp_events = self.drop_events = 0
        self.start_z = float(self.obs["achieved_goal"][2])
        self.reached = self.contacted = self.lifted = self.previous_contact = self.grasped = False
        self.native_success = False

    def record_events(self, obs, info):
        grasp = bool(info["grasp_event"] or (not self.obs["holding"][0] and obs["holding"][0]))
        self.legal_grasp |= grasp
        self.grasp_events += int(info["grasp_event"])
        self.drop_events += int(info.get("drop_event_count", info["drop_event"]))
        return grasp

    def start_log(self):
        return {"start_kind": self.start_kind, "aligned_start_probability": self.start_probability,
                "aligned_start_requested": self.alignment_requested, "completed_episodes_at_reset": self.completed_at_reset,
                "initial_hand": self.initial_hand.tolist(), "initial_gripper_quat_xyzw": self.initial_hand_quat.tolist(),
                "initial_cube": self.initial_cube.tolist(), "initial_cube_euler_xyz": self.initial_cube_euler.tolist(),
                "goal": self.initial_goal.tolist()}

    def measure(self, obs):
        robot, obj = obs["observation"], obs["achieved_goal"]
        near = bool(np.linalg.norm(robot[:3] - obj) <= 0.05)
        lifted = float(obj[2]) - self.start_z >= 0.02
        contact = bool(near and robot[6] <= 0.06 and positive_contacts(self.env))
        self.reached |= near
        self.contacted |= contact
        self.lifted |= lifted
        self.grasped |= contact and self.previous_contact and lifted
        self.previous_contact = contact

def _confirmed_grasp(item):
    return item.event == "grasp" and not item.obs["holding"][0] and bool(item.next_obs["holding"][0])

def hindsight_stage_steps(path):
    """First one-based synthetic action completing each milestone on a verified path."""
    steps = {}
    grasp_position = None
    for item in path:
        after = item.next_obs
        box = after["achieved_goal"]
        if grasp_position is None:
            if "reached" not in steps and np.linalg.norm(after["observation"][:3] - box) <= 0.05:
                steps["reached"] = item.episode_step
            if _confirmed_grasp(item):
                steps["grasped"] = item.episode_step
                grasp_position = box
        elif item.obs["holding"][0] and after["holding"][0]:
            delta = box - grasp_position
            if delta[2] >= 0.02:
                steps.setdefault("lifted", item.episode_step)
            if np.linalg.norm(delta[:2]) >= 0.02:
                steps.setdefault("carried", item.episode_step)
            if item.event == "place" and np.linalg.norm(box - after["desired_goal"]) < GOAL_RADIUS:
                steps.setdefault("placed", item.episode_step)
    return steps

def _actions_in_support(path):
    pose = np.stack([t.obs["observation"] for t in path])
    physical_low, physical_high = bounds_numpy(pose[:, :3], pose[:, 6])
    commands = np.stack([t.action for t in path])
    # Older saved trajectories may round a state-dependent stop outward by a
    # few ULPs. The native command range itself is exact.
    if not np.all((np.abs(commands) <= 1.) & (commands >= physical_low - HER_BOUND_ROUNDOFF)
                  & (commands <= physical_high + HER_BOUND_ROUNDOFF)):
        return False
    states = torch.from_numpy(np.stack([encode(t.obs) for t in path]))
    actions = torch.from_numpy(commands)
    low, high = action_bounds(states)
    return bool(((low - HER_BOUND_ROUNDOFF <= actions) & (actions <= high + HER_BOUND_ROUNDOFF)).all())

def _accepted_hindsight(items, diagnostics=None, *, bounded_actions=False):
    """Keep or reject whole candidates. Older unmarked records use a clock reset as their boundary."""
    starts = [i for i, item in enumerate(items) if item.starts_trajectory]
    if not starts:
        starts = [i for i in range(1, len(items)) if items[i].episode_step <= items[i - 1].episode_step]
    if items and (not starts or starts[0] != 0):
        starts.insert(0, 0)
    for i, stop in zip(starts, starts[1:] + [len(items)]):
        path = items[i:stop]
        hit = next((t for t in path if t.event == "collision" or t.collision_phase is not None), None)
        if hit is not None:
            reason = f"{hit.collision_phase}_collision" if hit.collision_phase in ("sweep", "close", "carry") else "unverified"
        elif not any(_confirmed_grasp(t) for t in path):
            reason = "no_grasp"
        elif bounded_actions and not _actions_in_support(path):
            reason = "action_bounds"
        else:
            yield path
            continue
        if diagnostics is not None:
            diagnostics[reason] = diagnostics.get(reason, 0) + 1

def her_keep_probability(episode_number, anneal_episodes, max_probability=HER_MAX_PROBABILITY):
    """Cosine retention by one-based completed real episode, pooled across environments."""
    if episode_number >= anneal_episodes:
        return 0.0
    progress = (episode_number - 1) / (anneal_episodes - 1)
    return float(max_probability * 0.5 * (1.0 + np.cos(np.pi * progress)))

def record_hindsight(hindsight, items, counts, diagnostics=None, *, keep_probability=1.0,
                     selection_rng=None, skipped_paths=None, bounded_actions=False,
                     admit_path=None, quota_skipped_paths=None):
    """Count milestones only after a whole verified path passes scheduling and admission."""
    if diagnostics is None:
        diagnostics = {}
    paths = list(_accepted_hindsight(items, diagnostics, bounded_actions=bounded_actions))
    counts["her_source_episodes"] += 1
    counts["her_sources_with_output" if paths else "her_sources_without_output"] += 1
    counts["her_eligible_trajectories"] += len(paths)
    for reason in HER_REJECTION_REASONS:
        counts[f"her_rejected_{reason}"] += diagnostics.get(reason, 0)
    selected = []
    for path in paths:
        if keep_probability <= 0 or (keep_probability < 1 and selection_rng.random() >= keep_probability):
            counts["her_schedule_skipped"] += 1
            if skipped_paths is not None:
                skipped_paths.append(path)
            continue
        if admit_path is not None and not admit_path(path):
            counts["her_replay_quota_skipped"] += 1
            if quota_skipped_paths is not None:
                quota_skipped_paths.append(path)
            continue
        selected.append(path)
        stage_steps = hindsight_stage_steps(path)
        for stage in stage_steps:
            counts[f"her_ppo_{stage}_trajectories"] += 1
        placed = "placed" in stage_steps
        counts["fake_grasp_success"] += 1
        counts["fake_place_success"] += placed
        counts["her_grasp_without_place"] += not placed
        for item in path:
            counts["fake_place" if item.obs["holding"][0] else "fake_grasp"] += 1
            counts["fake_timeouts"] += item.timed_out
    counts["her_trajectories"] += len(selected)
    hindsight.extend(selected)
    return [t for path in selected for t in path]

def hindsight_episode_report(scene, items, diagnostics=None, *, skipped_paths=(), quota_skipped_paths=()):
    """Report accepted trajectories in world XYZ metres and rejected candidate counts for one source."""
    source = scene.episode[0][0]
    trajectories = []
    rejected = {reason: (diagnostics or {}).get(reason, 0) for reason in HER_REJECTION_REASONS}
    kept = list(_accepted_hindsight(items, rejected))
    outcomes = [(path, "admitted") for path in kept]
    outcomes.extend((path, "schedule") for path in skipped_paths)
    outcomes.extend((path, "buffer_quota") for path in quota_skipped_paths)
    for path, admission in outcomes:
        first, last = path[0].obs, path[-1]
        stage_steps = hindsight_stage_steps(path)
        grasp_step = next(i for i, t in enumerate(path) if _confirmed_grasp(t))
        grasp = path[grasp_step]
        carry_widths = [1000.0 * float(t.next_obs["observation"][6]) for t in path
                        if t.obs["holding"][0] and t.next_obs["holding"][0]]
        trajectories.append({
            "transitions": len(path),
            "used_for_training": admission == "admitted", "admission": admission,
            "stage_steps": stage_steps,
            "initial_hand_xyz": first["observation"][:3].tolist(),
            "initial_box_xyz": first["achieved_goal"].tolist(), "goal_xyz": first["desired_goal"].tolist(),
            "initial_aperture_mm": 1000.0 * float(first["observation"][6]),
            "approach_steps": grasp_step,
            "max_abs_approach_gripper_command": max((abs(float(t.action[3])) for t in path[:grasp_step]), default=0.0),
            "grasp_gripper_command": float(grasp.action[3]),
            "last_event": last.event, "last_reward": float(last.reward),
            "grasp": True, "grasp_width_mm": 1000.0 * float(grasp.next_obs["observation"][6]),
            "carry_widths_mm": carry_widths,
            "place": "placed" in stage_steps,
            "timeout": bool(last.timed_out),
            "task_terminated": bool(last.timed_out or last.event == "place"),
        })
    return {"seed": scene.seed, "start_step": scene.episode_start_step, "source_steps": len(scene.episode),
            "source_initial_hand_xyz": source["observation"][:3].tolist(),
            "source_initial_box_xyz": source["achieved_goal"].tolist(), "source_goal_xyz": source["desired_goal"].tolist(),
            "generated": bool(trajectories), "training_trajectories": len(kept), "schedule_skipped": len(skipped_paths),
            "replay_quota_skipped": len(quota_skipped_paths),
            "trajectories": trajectories, "rejected_candidates": rejected}

def record_skipped_hindsight(scene, completed, episode_number, counts, log, **stage_probabilities):
    counts["her_anneal_skipped_episodes"] += 1
    if log is None:
        return
    report = {"seed": scene.seed, "episode_number": episode_number, "completed_at_policy_step": completed,
              "keep_probability": 0.0, **stage_probabilities, "source_steps": scene.env.episode_steps,
              "generation_attempted": False, "start_step": scene.episode_start_step,
              "source_initial_hand_xyz": scene.initial_hand.tolist(), "source_initial_box_xyz": scene.initial_cube.tolist(),
              "source_goal_xyz": scene.initial_goal.tolist(), "generated": False, "training_trajectories": 0,
              "schedule_skipped": 0, "replay_quota_skipped": 0, "trajectories": [],
              "rejected_candidates": dict.fromkeys(HER_REJECTION_REASONS, 0),
              "source_start_kind": getattr(scene, "start_kind", "natural"),
              "source_aligned_start_probability": getattr(scene, "start_probability", 0.0)}
    log.write(json.dumps(report, allow_nan=False) + "\n")

def finish_hindsight(scene, completed, args, hindsight, counts, log, *, episode_number,
                     keep_probability=None, admit_path=None):
    keep = keep_probability
    if keep is None:
        keep = her_keep_probability(episode_number, args.her_anneal_episodes,
                                    getattr(args, "her_max_probability", HER_MAX_PROBABILITY))
    if keep == 0:
        record_skipped_hindsight(scene, completed, episode_number, counts, log)
        return
    diagnostics = {}
    geometry_seed, selection_seed = np.random.SeedSequence(scene.seed).spawn(2)
    items = generate(scene.episode, np.random.default_rng(geometry_seed), reward_type=args.reward,
                     weights=args.weights, episode_horizon=scene.env.episode_horizon,
                     bounded_actions=True, diagnostics=diagnostics)
    if not items and not diagnostics:
        diagnostics["no_candidate"] = 1
    skipped, over_quota = [], []
    selected = record_hindsight(hindsight, items, counts, diagnostics, bounded_actions=True,
                                keep_probability=keep, selection_rng=np.random.default_rng(selection_seed),
                                skipped_paths=skipped, admit_path=admit_path, quota_skipped_paths=over_quota)
    if log is not None:
        report = hindsight_episode_report(scene, selected, diagnostics, skipped_paths=skipped, quota_skipped_paths=over_quota)
        report["completed_at_policy_step"] = completed
        report["episode_number"] = episode_number
        report["keep_probability"] = keep
        report["generation_attempted"] = True
        report["source_start_kind"] = getattr(scene, "start_kind", "natural")
        report["source_aligned_start_probability"] = getattr(scene, "start_probability", 0.0)
        log.write(json.dumps(report, allow_nan=False) + "\n")

def encode_hindsight(hindsight, device, *, bounded_actions=False, head_geometry="none"):
    """Encode complete verified candidates with their own rewards, terminals and trace boundaries."""
    states, next_states, actions, rewards = [], [], [], []
    physical_poses = []
    terminals, boundaries = [], []
    for episode in (path for donor in hindsight for path in _accepted_hindsight(donor, bounded_actions=bounded_actions)):
        for i, item in enumerate(episode):
            state = encode(item.obs, head_geometry=head_geometry)
            if i and (item.episode_step != episode[i - 1].episode_step + 1
                      or not np.array_equal(next_states[-1], state)):
                boundaries[-1] = True
            terminal = item.timed_out or item.event in ("place", "timeout")
            states.append(state)
            next_states.append(encode(item.next_obs, head_geometry=head_geometry))
            actions.append(item.action)
            if bounded_actions:
                physical_poses.append(item.obs["observation"])
            rewards.append(item.reward)
            terminals.append(terminal)
            boundaries.append(terminal or i == len(episode) - 1)

    def tensor(column, dtype, *trailing_shape):
        return torch.as_tensor(np.asarray(column), dtype=dtype, device=device).reshape(len(states), 1, *trailing_shape)

    encoded_dim = STATE_DIM + HEAD_GEOMETRY_DIMS[head_geometry]
    rollout = (tensor(states, torch.float32, encoded_dim), tensor(next_states, torch.float32, encoded_dim),
               tensor(rewards, torch.float32), tensor(terminals, torch.bool),
               tensor(boundaries, torch.bool))
    commands = tensor(actions, torch.float32, ACTION_DIM)
    if bounded_actions and len(commands):
        pose = np.stack(physical_poses)
        physical_low, physical_high = (tensor(x, torch.float32, ACTION_DIM)
                                       for x in bounds_numpy(pose[:, :3], pose[:, 6]))
        low, high = action_bounds(rollout[0])
        # A true stop uses the censored tail mass. Keep legitimate interior commands
        # inside the encoded bounds even when float32 pose scaling shifts a limit.
        interior = commands.clamp(torch.nextafter(low, high), torch.nextafter(high, low))
        commands = torch.where(commands <= physical_low, low,
                               torch.where(commands >= physical_high, high, interior))
    return rollout, commands

def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
