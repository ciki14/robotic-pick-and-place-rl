"""Train Panda with natural resets, XYZ approach demonstrations and real-carry HER."""

import argparse
import json
import math
import sys
import time
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from ddpg_goal_relabel.agent import DEFAULT_ACTOR_LOGIT_L2, DEFAULT_OUTPUT_ACTIVATION, OUTPUT_ACTIVATIONS, DDPG, OUNoise
from ddpg_goal_relabel.hindsight import finish_ddpg_hindsight, pick_jitter_stats, stage_keep_probabilities
from ddpg_goal_relabel.pick_demo import (
    DEFAULT_RLFD_OPEN_RADIUS, legacy_open_approach_action, ready_for_handoff,
    scripted_approach_action, scripted_pick_action,
)
from ddpg_goal_relabel.pick_motion import (DEFAULT_JITTER_MAX_NET_RATIO, DEFAULT_JITTER_MIN_EXCURSION,
                                           DEFAULT_JITTER_WINDOW_STEPS)
from ddpg_goal_relabel.replay import DEFAULT_MAX_HER_FRACTION, ReplayBuffer
from ddpg_goal_relabel.reporting import (
    configure_cli_output, count_collisions, count_episode, format_episode, future_place_totals, new_group_totals,
)
from goal_relabel_trial.action_bounds import bounds_numpy
from goal_relabel_trial.episode_rates import RecentEpisodes
from goal_relabel_trial.object_observation import make_env
from goal_relabel_trial.relative_geometry import HEAD_GEOMETRY_DIMS
from goal_relabel_trial.reward_rules import DEFAULT_RELEASE_PENALTY_MODE, RewardWeights
from goal_relabel_trial.synthetic import HER_OBJECT_START
from goal_relabel_trial.train import (
    DEFAULT_EPISODE_HORIZON, HER_METRICS,
    HER_STAGE_DEFINITIONS, HIDDEN_SIZES, INPUT_LAYOUT, STATE_DIM, Scene, donor_frame,
    aligned_probability, encode, finish_hindsight, training_start, write_json,
)
from goal_relabel_trial.training_resume import (
    capture_rng, interrupted, load_resume, log_offset, open_run_log, parse_run_args,
    restore_rng, restore_scene, run_lock, save_resume, scene_state,
)

HER_GENERATION_EPISODES = 500
MAX_TRAINING_STEPS = 409600
DEFAULT_NOISE_SIGMA_END = 0.03
# Editable training defaults. The CLI and the notebook accept the same keys.
DEFAULTS = {
    "reward": "sparse", "head_geometry": "both", "actor_use_time": False,
    "output_activation": DEFAULT_OUTPUT_ACTIVATION,
    "pick_demo_probability": 1.0, "pick_demo_max_grasps": None,
    "aligned_start_probability": 0.5, "aligned_start_anneal_episodes": 500,
    "rlfd_open_radius": DEFAULT_RLFD_OPEN_RADIUS,
    "aligned_hold_closed_probability": 0.5,  # Per confirmed assisted policy grasp.
    "synthetic": True, "her_keep_probability": 1.0, "her_generation_episodes": HER_GENERATION_EPISODES,
    "her_pick_keep_probability": 1.0, "her_place_keep_probability": 1.0,
    "her_pick_generation_episodes": None, "her_place_generation_episodes": None,
    "her_pick_prefixes_per_episode": 2, "her_future_goals_per_carry": 1,
    "her_pick_filter_jitter": True, "her_pick_jitter_window_steps": DEFAULT_JITTER_WINDOW_STEPS,
    "her_pick_jitter_min_excursion": DEFAULT_JITTER_MIN_EXCURSION,
    "her_pick_jitter_max_net_ratio": DEFAULT_JITTER_MAX_NET_RATIO,
    "max_her_fraction": DEFAULT_MAX_HER_FRACTION, "protect_her_buffer": True, "protect_demo_buffer": True,
    "steps": MAX_TRAINING_STEPS, "episode_horizon": DEFAULT_EPISODE_HORIZON, "goal_tolerance": 0.01,
    "seed": 42, "batch_size": 128, "buffer_size": 100000,
    "per_alpha": 0.6, "per_beta": 0.4, "per_epsilon": 1e-6,
    "actor_logit_l2": DEFAULT_ACTOR_LOGIT_L2,
    "actor_lr": 3e-4, "critic_lr": 5e-4, "gamma": 0.99, "tau": 0.005,
    "noise_sigma": 0.2, "noise_theta": 0.15,
    "noise_anneal_steps": min(600_000, MAX_TRAINING_STEPS * 3 // 4),
    "device": "cuda:0", "render": False, "checkpoint_every": 10000,
    "weight_arm": 0.5, "weight_gripper": 0.1, "weight_time": 0.25, "weight_collision": 0.0,
    "weight_pick_collision": 1.0, "weight_grasp": 10.0, "weight_place": 20.0,
    "weight_distance": 1.0, "weight_timeout": 25.0, "weight_drop": 15.0,
}

RLFD_STRATEGY = "rlfd_pick_future_place"
PICK_HER_STRATEGY = "pick_prefix_future_place"
ALIGNED_RLFD_STRATEGY = "aligned_rlfd_pick_future_place"
OPEN_APPROACH_STRATEGY = "open_approach_policy_grasp_future_place"
XYZ_APPROACH_STRATEGY = "xyz_approach_policy_gripper_future_place"
APPROACH_STRATEGIES = (OPEN_APPROACH_STRATEGY, XYZ_APPROACH_STRATEGY)
DEFAULT_STRATEGY = XYZ_APPROACH_STRATEGY


def exploration_sigma(args, steps):
    """Cosine decay by completed real environment steps, including scripted approaches."""
    duration = args.noise_anneal_steps
    if not duration or steps <= 0:
        return args.noise_sigma
    if steps >= duration:
        return args.noise_sigma_end
    remaining = 0.5 * (1.0 + math.cos(math.pi * steps / duration))
    return args.noise_sigma_end + (args.noise_sigma - args.noise_sigma_end) * remaining


def select_pick_demo(seed, completed, successes, probability, max_grasps):
    """Draw once per real episode, independently of the scene, actor, noise and replay RNGs."""
    return (max_grasps is None or successes < max_grasps) and probability > 0 and (
        probability == 1 or np.random.default_rng([seed, completed, 92431]).random() < probability)


def begin_collection_episode(env, args, run, strategy, *, scene=None, saved_scene=None):
    def draw_demo():
        return select_pick_demo(
            args.seed, run.episodes, run.pick_demo_successes, args.pick_demo_probability, args.pick_demo_max_grasps)

    # Historical RLfD selected demos before reset and forced them onto natural starts.
    historical_demo = strategy == RLFD_STRATEGY and (
        saved_scene.get("start_kind") == "demo" if saved_scene is not None else draw_demo())
    approach = strategy in APPROACH_STRATEGIES
    # The approach is executed by env.step, never by installing a pregrasp pose.
    alignment = 0.0 if historical_demo or approach else args.aligned_start_probability
    if scene is None:
        scene = Scene(env, args.seed, 1, aligned_start_probability=alignment,
                      aligned_start_anneal_episodes=args.aligned_start_anneal_episodes)
    else:
        scene.aligned_start_probability = alignment
        scene.reset(completed_episodes=run.episodes)
    scene.demo_grasped = False
    scene.demo_steps = 0
    scene.demo_open_steps = 0
    if historical_demo:
        scene.start_kind = "demo"
    if saved_scene is not None:
        # Restore the actual episode selection even if the grasp budget has since been met.
        restore_scene(scene, saved_scene)
        scene.pick_demo_selected = saved_scene.get("pick_demo_selected", historical_demo)
        if approach:
            return scene
    elif approach:
        probability = aligned_probability(run.episodes, args.aligned_start_probability,
                                          args.aligned_start_anneal_episodes)
        # Older command lines can optionally limit assistance. A single draw starts
        # the physical approach and its policy handoff together.
        if args.pick_demo_max_grasps is not None and run.aligned_policy["grasped"] >= args.pick_demo_max_grasps:
            probability = 0.0
        scene.start_probability = probability * args.pick_demo_probability
        scene.alignment_requested = np.random.default_rng([scene.seed, 73251]).random() < scene.start_probability
        scene.pick_demo_selected = scene.alignment_requested
        scene.approach_active = scene.pick_demo_selected
        scene.handoff_step = None
        scene.hold_closed_selected = False
        scene.force_hold_active = False
        if scene.pick_demo_selected:
            scene.start_kind = "assisted"
        return scene
    else:
        scene.pick_demo_selected = historical_demo or (
            strategy == ALIGNED_RLFD_STRATEGY and scene.start_kind == "aligned" and draw_demo())
    scene.hold_closed_selected = (not scene.pick_demo_selected
                                  and select_hold_closed(scene, args.aligned_hold_closed_probability))
    return scene


def select_hold_closed(scene, probability):
    """Draw once per aligned reset, independently of alignment, exploration and HER."""
    return scene.start_kind == "aligned" and probability > 0 and (
        probability == 1 or np.random.default_rng([scene.seed, 68412]).random() < probability)


def guide_approach(scene, policy_action, open_radius):
    """Keep opening from first entry into the radius until guidance ends."""
    obs = scene.obs
    if open_radius > 0 and (scene.demo_open_steps or
                            np.linalg.norm(obs["observation"][:3] - obs["achieved_goal"]) <= open_radius):
        scene.demo_open_steps += 1
    return scripted_approach_action(obs, policy_action, force_open=scene.demo_open_steps > 0)


def update_assistance(scene, action, obs, info, scripted, hold_probability, *, legacy_open=False, require_open=False):
    """End XYZ guidance on alignment, contact failure or a policy grasp during the approach."""
    if scripted:
        # A policy-controlled gripper can already secure the cube on the last guided step.
        captured = not legacy_open and info["grasp_event"] and obs["holding"][0]
        if captured:
            scene.approach_active = False
            scene.handoff_step = scene.demo_steps
        elif info["collision"]:
            scene.approach_active = False
            return
        elif not info.get("timeout") and ready_for_handoff(obs, require_open=legacy_open or require_open):
            scene.approach_active = False
            scene.handoff_step = scene.demo_steps
            return
        else:
            return
    lost = info.get("grip_lost", info["drop_event"])
    if not obs["holding"][0] or lost:
        scene.force_hold_active = False
    if (scene.handoff_step is not None and action[3] < 0 and info["grasp_event"]
            and obs["holding"][0] and not lost):
        rng = np.random.default_rng([scene.seed, scene.grasp_events, 68412])
        scene.force_hold_active = rng.random() < hold_probability
        scene.hold_closed_selected |= scene.force_hold_active


def collection_action(scene, policy_action):
    enabled = getattr(scene, "force_hold_active", scene.hold_closed_selected)
    if not (enabled and scene.legal_grasp and scene.obs["holding"][0]):
        return policy_action, False
    robot = scene.obs["observation"]
    action = policy_action.copy()
    lower, _ = bounds_numpy(robot[:3], robot[6])
    action[3] = lower[3]
    return action, True


def record_donor_step(scene, before, action, obs, info, terminated, truncated, *, real_future):
    after = donor_frame(scene.env, obs)
    after["_step_duration"] = info["step_duration"]
    if real_future:
        for key in ("grasp_event", "collision", "drop_event", "place_event"):
            after["_" + key] = info[key]
        after["_grip_lost"] = info.get("grip_lost", info["drop_event"])
        after["_carry_substeps"] = info.get("carry_substeps", ())
        after["_carry_continuous"] = info.get("carry_continuous", False)
        after["_terminated"], after["_truncated"] = terminated, truncated
    scene.episode.append((before, action.copy(), after))


def save_checkpoint(path, agent, steps, episodes, args, her_strategy, algorithm="DDPG"):
    tmp = path.with_suffix(".tmp")
    networks = ["actor", "critic", "target_actor", "target_critic"]
    if algorithm == "TD3":
        networks.extend(("critic2", "target_critic2"))
    torch.save({
        "algorithm": algorithm, "state_dim": STATE_DIM, "observation_layout": INPUT_LAYOUT,
        "hidden_sizes": HIDDEN_SIZES, "head_geometry": agent.actor.head_geometry, "steps": steps, "episodes": episodes,
        "episode_horizon": args.episode_horizon, "her_strategy": her_strategy,
        "goal_tolerance": args.goal_tolerance,
        "actor_logit_l2": agent.actor_logit_l2,
        "actor_use_time": agent.actor.actor_use_time,
        "release_penalty_mode": args.release_penalty_mode, "weights": asdict(args.weights),
        "output_activation": agent.actor.output_activation,
        **{name: getattr(agent, name).state_dict() for name in networks},
    }, tmp)
    tmp.replace(path)


def replay_composition(replay):
    return {"real_transitions": replay.real_size, "her_transitions": replay.her_size,
            "demo_transitions": replay.demo_size,
            "protect_demo_buffer": replay.protect_demo, "protect_her_buffer": replay.protect_her,
            "demo_evictions": replay.demo_evictions, "demo_replaced_by_real_grasp": replay.demo_replaced_by_real_grasp,
            "demo_replaced_by_her": replay.demo_replaced_by_her,
            "real_rejected_by_protection": replay.real_rejected_by_protection,
            "demo_rejected_by_protection": replay.demo_rejected_by_protection,
            "her_fraction": replay.her_size / len(replay) if len(replay) else 0.0,
            "her_paths_evicted": replay.her_paths_evicted, "her_paths_replaced_by_real_grasp": replay.real_grasp_evictions}


def hindsight_totals(counts):
    totals = future_place_totals(counts)
    totals.update({name: counts.get(name, 0) for name in ("her_pick_prefix_trajectories", "her_pick_prefix_transitions")})
    totals.update(pick_jitter_stats(counts.get("her_pick_jitter_checked", 0), counts.get("her_pick_jitter_rejected", 0)))
    return totals


def episode_totals():
    return dict.fromkeys(("episodes", "reached", "contacted", "grasped", "lifted", "placed",
                          "collision_episodes", "collision_steps"), 0)


def demo_totals(run):
    return {"group_totals": run.group_totals, "demo_totals": run.demo, "aligned_policy_totals": run.aligned_policy,
            "pick_demo_attempts": run.pick_demo_attempts, "approach_handoffs": run.approach_handoffs,
            "pick_demo_successes": run.pick_demo_successes, "pick_demo_steps": run.pick_demo_steps,
            "total_demo_draws": run.total_demo_draws}


@dataclass
class TrainingProgress:
    steps: int = 0
    episodes: int = 0
    updates: int = 0
    her_draws: int = 0
    total_her_draws: int = 0
    her_transitions: int = 0
    episode_return: float = 0.0
    elapsed_s: float = 0.0
    actor_loss: float | None = None
    critic_loss: float | None = None
    natural: dict = field(default_factory=episode_totals)
    aligned: dict = field(default_factory=episode_totals)
    aligned_policy: dict = field(default_factory=episode_totals)
    demo: dict = field(default_factory=episode_totals)
    group_totals: dict = field(default_factory=new_group_totals)
    pick_demo_attempts: int = 0
    pick_demo_successes: int = 0  # Grasp demonstrations in historical runs only.
    approach_handoffs: int = 0
    pick_demo_steps: int = 0
    episode_demo_draws: int = 0
    total_demo_draws: int = 0
    grasp_events: int = 0
    drop_events: int = 0
    pick_collisions: int = 0
    episode_pick_collisions: int = 0
    episode_collision_steps: int = 0
    episode_demo_collision_steps: int = 0
    episode_collision_cost: float = 0.0
    report_counts_from_step: int = 0
    forced_hold_steps: int = 0
    episode_forced_hold_steps: int = 0
    hold_closed_selected_episodes: int = 0
    event_counts_from_step: int = 0
    counts: dict = field(default_factory=lambda: dict.fromkeys(HER_METRICS, 0))


TRAINING_COMPONENTS = ("actor", "critic", "target_actor", "target_critic", "actor_optimizer", "critic_optimizer")


def train(args, *, algorithm="DDPG"):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Training requires an available CUDA GPU.")
    if device.index is None:
        device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    replay_seed, noise_seed = np.random.SeedSequence(args.seed).spawn(2)
    replay = ReplayBuffer(args.buffer_size, np.random.default_rng(replay_seed), alpha=args.per_alpha,
                          epsilon=args.per_epsilon, head_geometry=args.head_geometry, goal_tolerance=args.goal_tolerance,
                          max_her_fraction=args.max_her_fraction, protect_her=args.protect_her_buffer,
                          protect_demo=args.protect_demo_buffer)
    noise = OUNoise(noise_seed, sigma=args.noise_sigma, theta=args.noise_theta)
    if algorithm == "TD3":
        from ddpg_goal_relabel.train_td3 import Calibration
        from ddpg_goal_relabel.td3_agent import TD3
        agent = TD3(device, args.actor_lr, args.critic_lr, args.gamma, args.tau, head_geometry=args.head_geometry,
                    policy_delay=args.policy_delay, target_noise=args.target_noise, noise_clip=args.noise_clip,
                    output_activation=args.output_activation, actor_use_time=args.actor_use_time,
                    actor_logit_l2=args.actor_logit_l2)
    else:
        agent = DDPG(device, args.actor_lr, args.critic_lr, args.gamma, args.tau, head_geometry=args.head_geometry,
                     output_activation=args.output_activation, actor_use_time=args.actor_use_time,
                     actor_logit_l2=args.actor_logit_l2)
    args.weights = RewardWeights(**{f.name: getattr(args, "weight_" + f.name) for f in fields(RewardWeights)})
    env_id = "PandaPickAndPlaceDense-v3" if args.reward == "dense" else "PandaPickAndPlace-v3"
    saved = load_resume(args.out, algorithm) if args.resume else None
    if saved is not None and saved.get("goal_tolerance", 0.05) != args.goal_tolerance:
        raise ValueError("The training checkpoint and config disagree on the placement tolerance.")
    if saved is not None and saved.get("actor_logit_l2", 0.) != args.actor_logit_l2:
        raise ValueError("The training checkpoint and config disagree on the actor logit penalty.")
    if saved is not None and saved.get("rlfd_open_radius", 0.) != args.rlfd_open_radius:
        raise ValueError("The training checkpoint and config disagree on the RLfD opening radius.")
    if saved is not None and saved.get("actor_use_time", True) != args.actor_use_time:
        raise ValueError("The training checkpoint and config disagree on the actor's time input.")
    if saved is not None and saved.get("output_activation", "tanh") != args.output_activation:
        raise ValueError("The training checkpoint and run configuration specify different actor output activations.")
    calibration = Calibration(args, env_id, saved) if algorithm == "TD3" and args.mc else None
    archived_mc = saved.get("mc") if saved is not None and calibration is None else None
    discard_pending_mc = archived_mc is not None and archived_mc["pending"] is not None
    if discard_pending_mc:
        # Already applied critic updates stay in the model. Resume future rounds at the next refresh.
        archived_mc = {**archived_mc, "pending": None, "last_step": saved["steps"]}
    her_strategy = saved.get("her_strategy", "legacy") if saved is not None else DEFAULT_STRATEGY
    approach = her_strategy in APPROACH_STRATEGIES
    guide_xyz = her_strategy == XYZ_APPROACH_STRATEGY
    if her_strategy not in ("legacy", PICK_HER_STRATEGY, RLFD_STRATEGY, ALIGNED_RLFD_STRATEGY, *APPROACH_STRATEGIES):
        raise ValueError(f"Unknown DDPG checkpoint HER strategy {her_strategy!r}")
    use_demos = approach or her_strategy in (RLFD_STRATEGY, ALIGNED_RLFD_STRATEGY)
    real_future = her_strategy != "legacy"
    config = {
        **{k: v for k, v in vars(args).items() if k != "resume"}, "out": str(args.out),
        "weights": asdict(args.weights), "environment": env_id,
        "algorithm": algorithm, "device_name": torch.cuda.get_device_name(device),
        "observation_layout": INPUT_LAYOUT, "state_dim": STATE_DIM, "encoded_state_dim": agent.actor.encoded_dim,
        "hidden_sizes": HIDDEN_SIZES,
        "training_start": training_start(args),
        "her_stage_definitions": HER_STAGE_DEFINITIONS,
        "her_object_start": HER_OBJECT_START if args.synthetic and not use_demos else None,
        "her_schedule": ("Pick and place each use an inclusive episode cutoff and multiply their retention "
                         "probability by her_keep_probability." if real_future else
                         "Generate through the configured real episode, inclusive, with one retention probability."),
        "her_strategy": her_strategy,
        "her_pick_jitter_rejection_rate_definition": "Jitter rejections divided by physically verified pick "
                                                    "candidates actually screened, before scheduling and replay quota.",
        "replay_mode": "per",
        "demo_retention": ("At capacity only a physical grasp transition or admitted HER can replace a "
                           "scripted transition." if args.protect_demo_buffer else
                           "Scripted transitions follow regular real-transition eviction."),
        "her_retention": ("Whole paths, capped by fraction of occupied slots. Only verified HER or a real grasp "
                          "can evict the oldest HER path." if args.protect_her_buffer else
                          "Whole paths, capped by fraction of occupied slots. Real transitions can also evict "
                          "the oldest HER path when its turn arrives."),
    }
    if use_demos:
        config = {k: v for k, v in config.items() if not k.startswith("her_pick_")}
        config["her_schedule"] = "Only real continuous carries are eligible for future-goal place HER."
        if approach:
            config["training_start"] = "natural_reset"
            if guide_xyz and args.rlfd_open_radius > 0:
                config["pick_demo_eligibility"] = "annealed_xyz_approach_near_open"
                config["pick_training"] = ("RLfD guides XYZ, opens the gripper near the cube and hands control "
                                           "back to the policy when aligned and open.")
            elif guide_xyz:
                config["pick_demo_eligibility"] = "annealed_xyz_approach"
                config["pick_training"] = "RLfD guides XYZ only. The policy controls the gripper from reset."
            else:
                config["pick_demo_eligibility"] = "annealed_open_approach"
                config["pick_training"] = "RLfD moves open jaws to a pregrasp. The policy controls the first closure."
        else:
            config["pick_demo_eligibility"] = "verified_aligned" if her_strategy == ALIGNED_RLFD_STRATEGY else "natural"
            config["pick_training"] = f"Real transitions from policy actions and scripted grasps, using the {algorithm} objective."
    else:
        config["pick_demo_probability"] = 0.0
    run = TrainingProgress(**saved["progress"]) if saved is not None else TrainingProgress()
    rebuild_groups = saved is not None and "group_totals" not in saved["progress"]
    rebuild_recent = saved is not None and "recent_episodes" not in saved
    recent = RecentEpisodes(saved.get("recent_episodes", ()) if saved is not None else ())
    if run.steps > args.steps:
        raise ValueError(f"--max-steps must be at least the {run.steps} steps already saved.")
    if saved is not None:
        # Older runs recorded only natural starts and episode-level grasp statistics.
        run.natural.setdefault("episodes", run.episodes)
        if "aligned_policy" not in saved["progress"]:
            run.aligned_policy = run.aligned.copy()  # Historical demos all used natural starts.
        if "grasp_events" not in saved["progress"]:
            run.event_counts_from_step = run.steps
        if "report_counts_from_step" not in saved["progress"]:
            # Old checkpoints counted only pre-grasp collision steps and admitted HER.
            run.report_counts_from_step = run.steps
            for totals in (run.natural, run.demo, run.aligned, run.aligned_policy):
                count_collisions(totals, 0)
        if algorithm == "TD3":
            agent.load_state_dict(saved["agent"])
        else:
            for name in TRAINING_COMPONENTS:
                getattr(agent, name).load_state_dict(saved["agent"][name])
        replay.load_state_dict(saved["replay"])
        noise.state[:] = saved["noise_state"]
        noise.rng.bit_generator.state = saved["noise_rng"]
    else:
        save_checkpoint(args.out / "initial.pt", agent, 0, 0, args, her_strategy, algorithm)
    print(f"{algorithm} on {torch.cuda.get_device_name(device)} ({device}), {run.steps}/{args.steps} steps in {args.out}",
          flush=True)
    stages = list(HER_STAGE_DEFINITIONS)
    committed_steps = run.steps
    try:
        with ExitStack() as stack:
            stop = stack.enter_context(interrupted())
            env = stack.enter_context(closing(make_env(env_id, weights=args.weights, episode_horizon=args.episode_horizon,
                                                      goal_tolerance=args.goal_tolerance,
                                                      release_penalty_mode=args.release_penalty_mode,
                                                      render_mode="human" if args.render else "rgb_array")))
            scene = begin_collection_episode(env, args, run, her_strategy,
                                             saved_scene=saved["scene"] if saved is not None else None)
            offsets = {}
            if saved is not None:
                restore_rng(saved["rng"], device)
                offsets = saved["log_offsets"]
                del saved
            progress_path = args.out / "progress.jsonl"
            progress = stack.enter_context(open_run_log(progress_path, offsets.get("progress")))
            if rebuild_groups:
                # The log now ends at the committed offset. Recount once for pre-group checkpoints.
                with progress_path.open(encoding="utf-8") as history:
                    for line in history:
                        past = json.loads(line)
                        group = count_episode(run.group_totals, past)
                        if rebuild_recent:
                            recent.add(past["events"]["grasped"], past["events"]["placed"], group == "natural")
            elif rebuild_recent:
                recent.restore_log(progress_path)
            her_log = (stack.enter_context(open_run_log(args.out / "her_episodes.jsonl", offsets.get("her")))
                       if args.synthetic else None)
            mc_log = None
            start_mc_log = calibration is not None and "mc" not in offsets
            if calibration is not None or "mc" in offsets:
                mc_path = args.out / "mc_metrics.jsonl"
                mc_offset = offsets.get("mc")
                if args.resume and start_mc_log and mc_path.exists():
                    # A first-time enable may have created the log before committing its first offset.
                    mc_offset = 0
                mc_log = stack.enter_context(open_run_log(mc_path, mc_offset))
            write_json(args.out / "config.json", config)
            last_frame = time.monotonic()
            start_time = last_frame - run.elapsed_s

            def checkpoint():
                nonlocal committed_steps
                run.elapsed_s = time.monotonic() - start_time
                positions = {"progress": log_offset(progress)}
                if her_log is not None:
                    positions["her"] = log_offset(her_log)
                if mc_log is not None:
                    positions["mc"] = log_offset(mc_log)
                mc_state = calibration.state if calibration is not None else archived_mc
                save_resume(args.out, algorithm, {
                    "steps": run.steps, "progress": asdict(run), "scene": scene_state(scene),
                    "recent_episodes": recent.snapshot(),
                    "actor_logit_l2": args.actor_logit_l2,
                    "rlfd_open_radius": args.rlfd_open_radius,
                    "actor_use_time": args.actor_use_time, "goal_tolerance": args.goal_tolerance,
                    "agent": (agent.state_dict() if algorithm == "TD3" else
                              {name: getattr(agent, name).state_dict() for name in TRAINING_COMPONENTS}),
                    "output_activation": args.output_activation,
                    **({"mc": mc_state} if mc_state is not None else {}),
                    "replay": replay.state_dict(), "rng": capture_rng(device),
                    "noise_state": noise.state, "noise_rng": noise.rng.bit_generator.state,
                    "log_offsets": positions, "her_object_start": config["her_object_start"], "her_strategy": her_strategy,
                })
                committed_steps = run.steps

            if not args.resume or discard_pending_mc or start_mc_log:
                checkpoint()
            write_json(args.out / "status.json", {"status": "running", "steps": run.steps, "episodes": run.episodes,
                                                  "noise_sigma": exploration_sigma(args, run.steps),
                                                  "updates": run.updates, "her_strategy": her_strategy,
                                                  **demo_totals(run), "replay": replay_composition(replay)})
            pick_keep = place_keep = 0.0
            while not stop.requested:
                if calibration is not None and calibration.due(run.steps):
                    calibration.advance(run.steps, agent, mc_log, stop)
                    checkpoint()
                    if stop.requested:
                        break
                if run.steps >= args.steps:
                    break
                # The donor must contain every step from reset for all eligible episodes.
                if real_future:
                    pick_keep, place_keep = stage_keep_probabilities(args, run.episodes + 1)
                    if use_demos:
                        pick_keep = 0.0
                    keep = args.her_keep_probability if pick_keep or place_keep else 0.0
                else:
                    keep = args.her_keep_probability if args.synthetic and run.episodes < args.her_generation_episodes else 0.0
                env.record_carry_substeps = bool(place_keep and scene.obs["holding"][0])
                if keep > 0:
                    before = donor_frame(env, scene.obs)
                state = encode(scene.obs, head_geometry=args.head_geometry)
                scripted = scene.approach_active if approach else scene.pick_demo_selected and not scene.demo_grasped
                if scripted and not guide_xyz:
                    # Historical full-action scripts consumed no policy noise.
                    action = legacy_open_approach_action(scene.obs) if approach else scripted_pick_action(scene.obs)
                    forced = False
                else:
                    exploration = noise.scaled_sample(exploration_sigma(args, run.steps))
                    policy_action = agent.act(state, exploration)
                    if scripted:
                        action, forced = guide_approach(scene, policy_action, args.rlfd_open_radius), False
                    else:
                        action, forced = collection_action(scene, policy_action)
                obs, reward, terminated, truncated, info = env.step(action)
                if scripted:
                    run.pick_demo_attempts += int(scene.demo_steps == 0)
                    run.pick_demo_steps += 1
                    scene.demo_steps += 1
                    if not approach and info["grasp_event"] and obs["holding"][0]:
                        scene.demo_grasped = True
                        run.pick_demo_successes += 1
                run.episode_forced_hold_steps += int(forced)
                run.forced_hold_steps += int(forced)
                scene.resume_actions.append(action.copy())
                run.steps += 1
                if args.render:
                    time.sleep(max(0.0, last_frame + info["step_duration"] - time.monotonic()))
                    last_frame = time.monotonic()
                grasp_success = scene.record_events(obs, info)
                if approach:
                    update_assistance(scene, action, obs, info, scripted, args.aligned_hold_closed_probability,
                                      legacy_open=not guide_xyz, require_open=args.rlfd_open_radius > 0)
                    if scripted and scene.handoff_step is not None:
                        run.approach_handoffs += 1
                run.grasp_events += int(info["grasp_event"])
                run.drop_events += int(info.get("drop_event_count", info["drop_event"]))
                run.pick_collisions += int(info["pick_collision"])
                run.episode_pick_collisions += int(info["pick_collision"])
                if info["collision"]:
                    run.episode_collision_steps += 1
                    run.episode_demo_collision_steps += int(scripted)
                    run.episode_collision_cost += args.weights.collision + info["pick_collision_cost"]
                replay.add_real(state, action, reward, encode(obs, head_geometry=args.head_geometry), terminated,
                                grasp_success=grasp_success, demo=scripted)
                if keep > 0:
                    record_donor_step(scene, before, action, obs, info, terminated, truncated, real_future=bool(place_keep))
                scene.measure(obs)
                scene.obs = obs
                run.episode_return += reward
                ended = terminated or truncated
                if ended:
                    run.episodes += 1
                    run.hold_closed_selected_episodes += int(scene.hold_closed_selected)
                    before_future = future_place_totals(run.counts)
                if ended and args.synthetic:
                    if real_future:
                        run.her_transitions += finish_ddpg_hindsight(
                            scene, run.steps, args, run.counts, her_log, episode_number=run.episodes,
                            pick_keep=pick_keep, place_keep=place_keep, replay=replay, measured_place_goal=approach)
                    else:
                        paths = []
                        finish_hindsight(scene, run.steps, args, paths, run.counts, her_log, episode_number=run.episodes,
                                         keep_probability=keep, admit_path=replay.add_hindsight_path)
                        run.her_transitions += sum(map(len, paths))
                if len(replay) >= args.batch_size:
                    batch, sampled_her, indices, weights = replay.sample_prioritized(args.batch_size, args.per_beta, device)
                    actor_loss, run.critic_loss, td_errors = agent.update_with_td_errors(batch, weights)
                    if actor_loss is not None:
                        run.actor_loss = actor_loss
                    replay.update_priorities(indices, td_errors)
                    if not math.isfinite(run.critic_loss) or (actor_loss is not None and not math.isfinite(actor_loss)):
                        raise FloatingPointError(f"Nonfinite {algorithm} loss at step {run.steps}")
                    run.her_draws += sampled_her
                    run.total_her_draws += sampled_her
                    drawn_demos = replay.count_demo_draws(indices)
                    run.episode_demo_draws += drawn_demos
                    run.total_demo_draws += drawn_demos
                    run.updates += 1
                if ended:
                    events = {"reached": bool(scene.reached), "contacted": bool(scene.contacted),
                              "grasped": scene.legal_grasp, "lifted": bool(scene.lifted), "placed": bool(info["place_event"])}
                    collision_steps = run.episode_collision_steps
                    if approach and scene.pick_demo_selected:
                        # The script never closes. Attribute subsequent grasps only to the policy.
                        run.demo["episodes"] += 1
                        run.demo["reached"] += int(scene.handoff_step is not None)
                        count_collisions(run.demo, run.episode_demo_collision_steps)
                        collision_steps -= run.episode_demo_collision_steps
                        groups = [run.aligned, run.aligned_policy] if scene.handoff_step is not None else []
                    else:
                        groups = [getattr(run, scene.start_kind)]
                        if scene.start_kind == "aligned":
                            groups.append(run.demo if scene.pick_demo_selected else run.aligned_policy)
                    for totals in groups:
                        totals["episodes"] += 1
                        count_collisions(totals, collision_steps)
                        for name, occurred in events.items():
                            totals[name] += occurred
                    milestones = {name: run.counts[f"her_ppo_{name}_trajectories"] for name in stages}
                    row = {"steps": run.steps, "episode": run.episodes, "reset_seed": scene.seed, "events": events,
                           "noise_sigma": exploration_sigma(args, run.steps),
                           "episode_return": run.episode_return, "timeout": bool(info["timeout"]),
                           **scene.start_log(), "grasp_events": scene.grasp_events, "drop_events": scene.drop_events,
                           "hold_closed_selected": scene.hold_closed_selected, "forced_hold_steps": run.episode_forced_hold_steps,
                           "forced_hold_executed": run.episode_forced_hold_steps > 0,
                           "collision_steps": run.episode_collision_steps, "collision_cost": run.episode_collision_cost,
                           "demo_collision_steps": run.episode_demo_collision_steps,
                           "report_counts_from_step": run.report_counts_from_step,
                           "total_forced_hold_steps": run.forced_hold_steps, "pick_collisions": run.episode_pick_collisions,
                           "total_pick_collisions": run.pick_collisions,
                           "total_grasp_events": run.grasp_events, "total_drop_events": run.drop_events,
                           "event_counts_from_step": run.event_counts_from_step,
                           "natural_totals": run.natural, "aligned_totals": run.aligned, "updates": run.updates,
                           "pick_demo_selected": scene.pick_demo_selected, "episode_demo_steps": scene.demo_steps,
                           "episode_demo_grasped": scene.demo_grasped,
                           "demo_draws_this_episode": run.episode_demo_draws, **demo_totals(run),
                           "actor_loss": run.actor_loss, "critic_loss": run.critic_loss,
                           "her_keep_probability": keep, "her_draws_this_episode": run.her_draws,
                           "replay_mode": "per", "per_updates": run.updates, "replay": replay_composition(replay),
                           "her_replay_quota_skipped": run.counts["her_replay_quota_skipped"],
                           "total_her_draws": run.total_her_draws, "her_replay_stages": milestones,
                           "her_transitions_added": run.her_transitions, **hindsight_totals(run.counts),
                           "elapsed_s": round(time.monotonic() - start_time, 2)}
                    if real_future:
                        row.update(her_pick_keep_probability=pick_keep, her_place_keep_probability=place_keep)
                    row.update({f"episode_{name}": row[name] - previous for name, previous in before_future.items()})
                    if approach:
                        row["handoff_step"] = scene.handoff_step
                        row["demo_open_steps"] = scene.demo_open_steps
                    row["episode_group"] = count_episode(run.group_totals, row)
                    recent.add(events["grasped"], events["placed"], row["episode_group"] == "natural")
                    row["recent_100"] = recent.summary()
                    progress.write(json.dumps(row, allow_nan=False) + "\n")
                    print(format_episode(row, args.steps), flush=True)
                    run.episode_return, run.her_draws, run.episode_demo_draws = 0.0, 0, 0
                    run.episode_forced_hold_steps = run.episode_pick_collisions = 0
                    run.episode_collision_steps = run.episode_demo_collision_steps = 0
                    run.episode_collision_cost = 0.0
                    noise.reset()
                    begin_collection_episode(env, args, run, her_strategy, scene=scene)
                if run.steps % args.checkpoint_every == 0:
                    checkpoint()
                    save_checkpoint(args.out / "checkpoint.pt", agent, run.steps, run.episodes, args,
                                    her_strategy, algorithm)
            if committed_steps != run.steps:
                checkpoint()
            complete = run.steps == args.steps and (calibration is None or not calibration.due(run.steps))
            save_checkpoint(args.out / ("final.pt" if complete else "checkpoint.pt"),
                            agent, run.steps, run.episodes, args, her_strategy, algorithm)
            write_json(args.out / "status.json", {"status": "complete" if complete else "interrupted",
                       "noise_sigma": exploration_sigma(args, run.steps),
                       "steps": run.steps, "episodes": run.episodes, "updates": run.updates, "natural_totals": run.natural,
                       "aligned_totals": run.aligned, "total_grasp_events": run.grasp_events,
                       "her_strategy": her_strategy, "recent_100": recent.summary(), **demo_totals(run),
                       "hold_closed_selected_episodes": run.hold_closed_selected_episodes,
                       "total_forced_hold_steps": run.forced_hold_steps, "total_pick_collisions": run.pick_collisions,
                       "total_drop_events": run.drop_events, "release_penalty_mode": args.release_penalty_mode,
                       "event_counts_from_step": run.event_counts_from_step,
                       "report_counts_from_step": run.report_counts_from_step,
                       "her_transitions_added": run.her_transitions, "total_her_draws": run.total_her_draws,
                       **hindsight_totals(run.counts),
                       "per_updates": run.updates, "replay": replay_composition(replay),
                       "her_replay_quota_skipped": run.counts["her_replay_quota_skipped"]})
            if not complete:
                print(f'Saved at {run.steps}/{args.steps} steps. Continue with --resume "{args.out}".', flush=True)
    except BaseException as exc:
        write_json(args.out / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   "steps": run.steps, "last_checkpoint_steps": committed_steps, "error": repr(exc)})
        raise


def main(argv=None, *, algorithm="DDPG"):
    parser = argparse.ArgumentParser(description=f"Train Panda {algorithm} with physical pick demonstrations and HER.")
    parser.add_argument("--reward", choices=("sparse", "dense"))
    parser.add_argument("--aligned-start-probability", type=float,
                        help="Initial probability of a guided approach from natural reset.")
    parser.add_argument("--rlfd-open-radius", type=float,
                        help="Open during a guided approach within this 3D distance in metres. "
                             "Use 0 for XYZ-only guidance (default: %(default)s m).")
    parser.add_argument("--aligned-start-anneal-episodes", type=int,
                        help="Completed real episodes until approach assistance falls to zero. 0 disables it.")
    parser.add_argument("--pick-demo-probability", type=float,
                        help="Optional multiplier for the annealed approach probability (default 1).")
    parser.add_argument("--pick-demo-max-grasps", type=int,
                        help="Optional cap on assisted episodes with a confirmed policy grasp. 0 disables assistance.")
    parser.add_argument("--aligned-hold-closed-probability", type=float,
                        help="Chance per confirmed policy grasp in an assisted approach or after handoff to keep closing.")
    parser.add_argument("--protect-her-buffer", "--protect-her", action=argparse.BooleanOptionalAction,
                        help="Require a new verified HER path or real grasp to evict a HER path at capacity.")
    parser.add_argument("--protect-demo-buffer", action=argparse.BooleanOptionalAction,
                        help="Require a verified HER path or a real grasp transition to replace a scripted transition.")
    parser.add_argument("--head-geometry", choices=tuple(HEAD_GEOMETRY_DIMS),
                        help="Relative position and/or orientation features concatenated at the action head.")
    parser.add_argument("--synthetic", action=argparse.BooleanOptionalAction,
                        help="Enable future-goal place HER. Real pick demonstrations have independent controls.")
    parser.add_argument("--her-keep-probability", "--her-max-probability", type=float,
                        help="Fixed probability of retaining each verified HER path before generation stops.")
    parser.add_argument("--her-generation-episodes", "--her-anneal-episodes", type=int,
                        help="Default last real episode for HER, inclusive. A stage may set its own cutoff.")
    pick_her_group = parser.add_argument_group("Pick HER options for resuming historical runs only")
    for stage, group in (("pick", pick_her_group), ("place", parser)):
        group.add_argument(f"--her-{stage}-keep-probability", type=float,
                           help=f"Multiply global retention by this {stage} probability. 0 disables this source.")
        group.add_argument(f"--her-{stage}-generation-episodes", type=int,
                           help=f"Override the inclusive cutoff for {stage} HER. 0 disables this source.")
    pick_her_group.add_argument("--her-pick-prefixes-per-episode", type=int,
                            help="Maximum number of verified pick prefixes generated from a real episode.")
    pick_her_group.add_argument("--her-pick-filter-jitter", action=argparse.BooleanOptionalAction,
                            help="Reject physically verified pick HER prefixes with repeated wrist reversals.")
    pick_her_group.add_argument("--her-pick-jitter-window-steps", type=int,
                            help="Maximum number of control actions in a local reversal window.")
    pick_her_group.add_argument("--her-pick-jitter-min-excursion", type=float,
                            help="Minimum displacement in metres for a significant wrist motion.")
    pick_her_group.add_argument("--her-pick-jitter-max-net-ratio", type=float,
                            help="Maximum ratio of net displacement to path length for jitter.")
    parser.add_argument("--her-future-goals-per-carry", type=int,
                        help="Maximum number of distinct achieved goals sampled from a real carry segment.")
    parser.add_argument("--steps", "--max-steps", type=int,
                        help="Cumulative real environment step limit, including steps before resuming.")
    parser.add_argument("--goal-tolerance", type=float, help="3D center distance in metres for placement and future HER.")
    parser.add_argument("--episode-horizon", type=int, help="Maximum number of real control actions per episode.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--buffer-size", type=int)
    parser.add_argument("--max-her-fraction", type=float,
                        help="Maximum fraction of currently stored transitions that may be synthetic (default: %(default)s).")
    parser.add_argument("--per-alpha", type=float, help="Priority exponent for all DDPG replay updates.")
    parser.add_argument("--per-beta", type=float, help="Fixed exponent for PER importance weights.")
    parser.add_argument("--per-epsilon", type=float, help="Positive offset added to absolute TD error.")
    parser.add_argument("--actor-lr", type=float)
    parser.add_argument("--actor-logit-l2", type=float,
                        help="Penalty on the sum of squared pre-activation actor outputs. Set to 0 to disable.")
    parser.add_argument("--critic-lr", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--tau", type=float)
    parser.add_argument("--output-activation", choices=OUTPUT_ACTIVATIONS,
                        help="Actor output activation before mapping to the legal action range.")
    parser.add_argument("--actor-use-time", action=argparse.BooleanOptionalAction,
                        help="Expose episode progress to the actor. Critics always receive progress.")
    parser.add_argument("--noise-sigma", "--noise-sigma-start", type=float,
                        help="Initial OU exploration scale in legal action half-ranges.")
    parser.add_argument("--noise-sigma-end", type=float,
                        help="Final OU exploration scale. Set to 0 for deterministic policy actions after decay.")
    parser.add_argument("--noise-anneal-steps", type=int,
                        help="Cosine decay length in cumulative real steps. 0 keeps the initial scale constant.")
    parser.add_argument("--noise-theta", type=float, help="OU mean reversion per control action, in [0, 2).")
    parser.add_argument("--device")
    parser.add_argument("--render", action=argparse.BooleanOptionalAction,
                        help="Show the training environment in PyBullet.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", type=Path, help="Continue a saved run in this directory.")
    parser.add_argument("--checkpoint-every", type=int, help="Real steps between checkpoints.")
    for field in fields(RewardWeights):
        parser.add_argument("--weight-" + field.name.replace("_", "-"), type=float)
    parser.set_defaults(**DEFAULTS, release_penalty_mode=DEFAULT_RELEASE_PENALTY_MODE)
    if argv is None:
        configure_cli_output()
        argv = sys.argv[1:]
    if algorithm == "TD3":
        from ddpg_goal_relabel.train_td3 import add_arguments, validate_arguments
        add_arguments(parser)
    args = parse_run_args(parser, argv or ["--render"], algorithm)
    if algorithm == "TD3":
        validate_arguments(parser, args)
    if (not 0 <= args.pick_demo_probability <= 1
            or (args.pick_demo_max_grasps is not None and args.pick_demo_max_grasps < 0)):
        parser.error("Use --pick-demo-probability in [0, 1] and a nonnegative --pick-demo-max-grasps.")
    if (not 0 <= args.aligned_start_probability <= 1 or not 0 <= args.aligned_hold_closed_probability <= 1
            or args.aligned_start_anneal_episodes < 0):
        parser.error("Use aligned-start and hold-closed probabilities in [0, 1] and a nonnegative annealing interval.")
    # The alignment region extends just under 1 cm from the cube center.
    if args.rlfd_open_radius != 0 and not 0.01 <= args.rlfd_open_radius < math.inf:
        parser.error("--rlfd-open-radius must be 0 or a finite distance of at least 0.01 m.")
    if not 0 < args.goal_tolerance < math.inf:
        parser.error("--goal-tolerance must be a positive finite distance in metres.")
    if not args.device.startswith("cuda"):
        parser.error("Training requires a CUDA device.")
    if min(args.seed, args.her_generation_episodes, args.her_pick_prefixes_per_episode,
           args.her_future_goals_per_carry) < 0 or min(
            args.steps, args.episode_horizon, args.batch_size, args.buffer_size, args.checkpoint_every) < 1:
        parser.error("Use positive training counts and a nonnegative seed and HER generation limit.")
    if args.batch_size > args.buffer_size:
        parser.error("--batch-size exceeds --buffer-size.")
    if any(n is not None and n < 0 for n in (args.her_pick_generation_episodes, args.her_place_generation_episodes)):
        parser.error("Use nonnegative pick and place HER generation cutoffs.")
    if (args.her_pick_jitter_window_steps < 3 or not 0 < args.her_pick_jitter_min_excursion < math.inf
            or not 0 <= args.her_pick_jitter_max_net_ratio <= 1):
        parser.error("Pick jitter requires a window of at least 3 actions, a finite positive excursion in metres, "
                     "and a net displacement ratio in [0, 1].")
    if not 0 <= args.max_her_fraction <= 1:
        parser.error("--max-her-fraction must be in [0, 1].")
    if not 0 <= args.per_alpha <= 1 or not 0 <= args.per_beta <= 1 or not 0 < args.per_epsilon < math.inf:
        parser.error("Use PER alpha and beta in [0, 1] and a finite positive epsilon.")
    if (not all(0 <= p <= 1 for p in (args.her_keep_probability, args.her_pick_keep_probability,
                                      args.her_place_keep_probability, args.gamma)) or not 0 < args.tau <= 1):
        parser.error("Use probabilities and gamma in [0, 1], and tau in (0, 1].")
    if not all(math.isfinite(x) and x > 0 for x in (args.actor_lr, args.critic_lr)):
        parser.error("Use finite positive learning rates.")
    if not math.isfinite(args.actor_logit_l2) or args.actor_logit_l2 < 0:
        parser.error("--actor-logit-l2 must be finite and nonnegative.")
    if args.noise_sigma_end is None:
        args.noise_sigma_end = min(DEFAULT_NOISE_SIGMA_END, args.noise_sigma)
    if not 0 <= args.noise_sigma_end <= args.noise_sigma < math.inf or not 0 <= args.noise_theta < 2:
        parser.error("Use finite OU scales 0 <= end <= start and noise theta in [0, 2).")
    if args.noise_anneal_steps < 0:
        parser.error("--noise-anneal-steps must be nonnegative.")
    if args.out is None:
        runs_dir = HERE / "runs"
        runs_dir.mkdir(exist_ok=True)
        args.out = Path(mkdtemp(prefix=f"{algorithm.lower()}_{args.reward}_s{args.seed}_", dir=runs_dir))
    elif not args.resume:
        args.out = args.out.resolve()
        if args.out.exists() and not args.out.is_dir():
            parser.error("--out must name a directory.")
        args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out, fresh=not args.resume):
        train(args, algorithm=algorithm)


if __name__ == "__main__":
    main()
