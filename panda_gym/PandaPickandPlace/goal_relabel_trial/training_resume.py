"""Durable training checkpoints and deterministic Panda episode reconstruction."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import signal
import threading
from types import SimpleNamespace

import numpy as np
import torch

if __package__:
    from .reward_rules import LEGACY_RELEASE_PENALTY_MODE
    from .run_lock import run_lock
    from .synthetic import HER_OBJECT_START
else:
    from reward_rules import LEGACY_RELEASE_PENALTY_MODE
    from run_lock import run_lock
    from synthetic import HER_OBJECT_START


RESUME_FILENAME = "training_state.pt"
_VERSION = 1


def parse_run_args(parser, argv, algorithm):
    """Use the original run's settings unless an operational setting is overridden."""
    args = parser.parse_args(argv)
    if args.resume is None:
        return args
    directory = Path(args.resume).resolve()
    if args.out is not None and Path(args.out).resolve() != directory:
        parser.error("--out and --resume must refer to the same run.")
    if not (directory / RESUME_FILENAME).is_file():
        parser.error(f"No {RESUME_FILENAME} in {directory}. Policy-only checkpoints cannot resume training.")
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot read the run configuration in {directory}: {exc}")
    if not isinstance(config, dict) or config.get("algorithm", "PPO") != algorithm:
        parser.error(f"The run in {directory} is incompatible with {algorithm}.")
    saved = {name: config[name] for name in vars(args) if name in config and name not in ("out", "resume")}
    # Older runs used only natural resets, paid the grasp bonus once, and
    # charged a squared gripper command. Their replay already holds those rewards.
    if "aligned_start_probability" in vars(args) and "aligned_start_probability" not in config:
        saved["aligned_start_probability"] = 0.0
    if "weight_drop" in vars(args) and "weight_drop" not in config:
        saved["weight_drop"] = None
    # Keep historical replay rewards and the collection policy consistent on resume.
    for name, old_value in (("weight_pick_collision", 0.0), ("aligned_hold_closed_probability", 0.0),
                            ("protect_her_buffer", True), ("protect_demo_buffer", False),
                            ("noise_theta", 0.15), ("noise_anneal_steps", 0),
                            ("actor_logit_l2", 0.0), ("actor_use_time", True), ("episode_horizon", 100),
                            ("goal_tolerance", 0.05),  # Older runs used the native Panda Gym tolerance.
                            ("release_penalty_mode", LEGACY_RELEASE_PENALTY_MODE),
                            ("her_pick_keep_probability", 1.0), ("her_place_keep_probability", 1.0),
                            ("her_pick_generation_episodes", None), ("her_place_generation_episodes", None),
                            ("her_pick_filter_jitter", False), ("output_activation", "tanh"), ("mc", True),
                            ("rlfd_open_radius", 0.0), ("pick_demo_probability", 0.0),
                            ("pick_demo_max_grasps", 0)):
        if name in vars(args) and name not in config:
            saved[name] = old_value
    args = parser.parse_args(argv, namespace=argparse.Namespace(**saved))
    adjustable = {"steps", "render", "device", "checkpoint_every", "protect_demo_buffer", "mc",
                  "noise_sigma_end", "noise_anneal_steps"}
    for name in saved.keys() - adjustable:
        if getattr(args, name) != saved[name]:
            parser.error(f"--{name.replace('_', '-')} must match the saved value {saved[name]!r} to resume.")
    args.out = args.resume = directory
    return args


def save_resume(out, algorithm, payload):
    """Publish an entire optimizer/replay snapshot after its serialized bytes reach disk."""
    path = Path(out) / RESUME_FILENAME
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save({"version": _VERSION, "algorithm": algorithm, "state": payload}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_resume(out, algorithm):
    # Full local training checkpoints include NumPy RNGs, replay arrays, and optimizer state.
    path = Path(out) / RESUME_FILENAME
    snapshot = torch.load(path, map_location="cpu", weights_only=False)
    if snapshot.get("algorithm") != algorithm or snapshot.get("version") != _VERSION:
        raise ValueError(f"Incompatible {algorithm} training checkpoint in {path}.")
    state = snapshot["state"]
    if state.get("her_object_start") not in (None, HER_OBJECT_START):
        raise ValueError(f"Resume this run on the branch that generates {state['her_object_start']} HER objects.")
    return state


def open_run_log(path, offset=None):
    """Drop uncommitted JSONL rows left by an interrupted update."""
    path = Path(path)
    if offset is None:
        return path.open("x", encoding="utf-8", buffering=1)
    with path.open("r+b") as stream:
        size = stream.seek(0, os.SEEK_END)
        if not isinstance(offset, int) or not 0 <= offset <= size:
            raise ValueError(f"Checkpoint offset {offset} outside {path} ({size} bytes).")
        if offset:
            stream.seek(offset - 1)
            if stream.read(1) != b"\n":
                raise ValueError(f"Checkpoint offset in {path} does not end at a complete JSONL row.")
        if size > offset:
            stream.truncate(offset)
    return path.open("a", encoding="utf-8", buffering=1)


def log_offset(stream):
    stream.flush()
    os.fsync(stream.fileno())
    return os.fstat(stream.fileno()).st_size


def capture_rng(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


@contextmanager
def interrupted():
    """Defer the first Ctrl+C until the trainer finishes its current consistent unit."""
    stop = SimpleNamespace(requested=False)
    if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
        yield stop
        return
    previous = signal.getsignal(signal.SIGINT)

    def request_stop(signum, frame):
        if stop.requested:
            raise KeyboardInterrupt
        stop.requested = True

    signal.signal(signal.SIGINT, request_stop)
    try:
        yield stop
    finally:
        signal.signal(signal.SIGINT, previous)


def reset_scene_physics(scene):
    """Clear the previous episode's Bullet contact manifolds before ordinary seeded reset."""
    env = scene.env
    if not all(name in vars(env) for name in ("client", "box_id", "robot_id")):
        return
    client = env.client
    base, orientation = client.getBasePositionAndOrientation(env.robot_id)
    # Moving the bodies apart expires cached contact impulses. No physics time
    # elapses, and env.reset immediately places the box at the new seeded pose.
    client.resetBasePositionAndOrientation(env.robot_id, (0, 0, 10), orientation)
    client.resetBasePositionAndOrientation(env.box_id, (0, 0, 5), (0, 0, 0, 1))
    client.performCollisionDetection()
    client.resetBasePositionAndOrientation(env.robot_id, base, orientation)


def scene_state(scene):
    """The live client belongs to the current process. The rest is episode bookkeeping."""
    return {key: value for key, value in vars(scene).items() if key != "env"}


def restore_scene(scene, saved):
    """Recreate live solver, wrapper clocks and contact history using the recorded actions."""
    scene.next_seed = saved["seed"]
    scene.reset(completed_episodes=saved.get("completed_at_reset", 0))
    obs = scene.obs
    actions = saved["resume_actions"]
    for i, action in enumerate(actions):
        obs, _, terminated, truncated, info = scene.env.step(action)
        scene.grasp_events += int(info["grasp_event"])
        scene.drop_events += int(info.get("drop_event_count", info["drop_event"]))
        if (terminated or truncated) and i != len(actions) - 1:
            raise ValueError(f"Episode {saved['seed']} ended early during checkpoint reconstruction.")
    for key, expected in saved["obs"].items():
        if key not in obs or not np.array_equal(obs[key], expected):
            raise ValueError(f"Episode {saved['seed']} observation {key!r} differs after replaying {len(actions)} actions.")
    if scene.seed != saved["seed"] or scene.next_seed != saved["next_seed"]:
        raise ValueError("The training checkpoint and reconstructed episode have different reset seeds.")
    vars(scene).update(saved)
