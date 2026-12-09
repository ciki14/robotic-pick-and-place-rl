"""Train the Panda pick-and-place DDPG copy with verified grasp relabelling."""

import argparse
import json
import math
import sys
import time
from contextlib import ExitStack, closing
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from ddpg_goal_relabel.agent import DDPG, OUNoise
from ddpg_goal_relabel.replay import DEFAULT_MAX_HER_FRACTION, ReplayBuffer
from goal_relabel_trial.object_observation import make_env
from goal_relabel_trial.relative_geometry import HEAD_GEOMETRY_DIMS
from goal_relabel_trial.reward_rules import DEFAULT_WEIGHTS, RewardWeights
from goal_relabel_trial.train import (
    DEFAULT_EPISODE_HORIZON, HER_METRICS,
    HER_STAGE_DEFINITIONS, HIDDEN_SIZES, INPUT_LAYOUT, STATE_DIM, Scene, donor_frame,
    encode, finish_hindsight, write_json,
)

HER_GENERATION_EPISODES = 500


def save_checkpoint(path, agent, steps, episodes):
    tmp = path.with_suffix(".tmp")
    torch.save({
        "algorithm": "DDPG", "state_dim": STATE_DIM, "observation_layout": INPUT_LAYOUT,
        "hidden_sizes": HIDDEN_SIZES, "head_geometry": agent.actor.head_geometry, "steps": steps, "episodes": episodes,
        "actor": agent.actor.state_dict(), "critic": agent.critic.state_dict(),
        "target_actor": agent.target_actor.state_dict(), "target_critic": agent.target_critic.state_dict(),
    }, tmp)
    tmp.replace(path)


def replay_composition(replay):
    return {"real_transitions": replay.real_size, "her_transitions": replay.her_size,
            "her_fraction": replay.her_size / len(replay) if len(replay) else 0.0,
            "her_paths_evicted": replay.her_paths_evicted, "her_paths_replaced_by_real_grasp": replay.real_grasp_evictions}


def train(args):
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
                          epsilon=args.per_epsilon, head_geometry=args.head_geometry,
                          max_her_fraction=args.max_her_fraction)
    noise = OUNoise(noise_seed, sigma=args.noise_sigma)
    agent = DDPG(device, args.actor_lr, args.critic_lr, args.gamma, args.tau, head_geometry=args.head_geometry)
    args.weights = RewardWeights(**{f.name: getattr(args, "weight_" + f.name) for f in fields(RewardWeights)})
    env_id = "PandaPickAndPlaceDense-v3" if args.reward == "dense" else "PandaPickAndPlace-v3"
    write_json(args.out / "config.json", {
        **vars(args), "out": str(args.out), "weights": asdict(args.weights), "environment": env_id,
        "algorithm": "DDPG", "device_name": torch.cuda.get_device_name(device),
        "observation_layout": INPUT_LAYOUT, "state_dim": STATE_DIM, "encoded_state_dim": agent.actor.encoded_dim,
        "hidden_sizes": HIDDEN_SIZES,
        "episode_horizon": DEFAULT_EPISODE_HORIZON, "training_start": "natural_reset",
        "her_stage_definitions": HER_STAGE_DEFINITIONS,
        "her_schedule": "Generate through the configured real episode, inclusive, using a fixed path retention "
                        "probability. Sample uniformly through that episode, then use proportional PER "
                        "over all stored transitions.",
        "her_retention": "Limit verified HER by its fraction of occupied transition slots. Only a new "
                         "verified HER path or a real confirmed grasp can evict the oldest HER path, as a whole.",
    })
    save_checkpoint(args.out / "initial.pt", agent, 0, 0)
    print(f"DDPG on {torch.cuda.get_device_name(device)} ({device}); saving to {args.out}", flush=True)
    steps = episodes = updates = per_updates = her_draws = total_her_draws = her_transitions = 0
    natural = dict.fromkeys(("reached", "contacted", "grasped", "lifted", "placed"), 0)
    counts = dict.fromkeys(HER_METRICS, 0)
    stages = list(HER_STAGE_DEFINITIONS)
    actor_loss = critic_loss = None
    try:
        with ExitStack() as stack:
            env = stack.enter_context(closing(make_env(env_id, weights=args.weights,
                                                      render_mode="human" if args.render else "rgb_array")))
            scene = Scene(env, args.seed, 1)
            progress = stack.enter_context((args.out / "progress.jsonl").open("x", encoding="utf-8", buffering=1))
            her_log = (stack.enter_context((args.out / "her_episodes.jsonl").open("x", encoding="utf-8", buffering=1))
                       if args.synthetic else None)
            episode_return = 0.0
            start_time = last_frame = time.monotonic()
            while steps < args.steps:
                # The donor must contain every step from reset for all eligible episodes.
                use_per = episodes + 1 > args.her_generation_episodes
                keep = args.her_keep_probability if args.synthetic and not use_per else 0.0
                if keep > 0:
                    before = scene.episode[-1][2] if scene.episode else donor_frame(env, scene.obs)
                state = encode(scene.obs, head_geometry=args.head_geometry)
                action = agent.act(state, noise.sample())
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                if args.render:
                    time.sleep(max(0.0, last_frame + info["step_duration"] - time.monotonic()))
                    last_frame = time.monotonic()
                grasp_success = bool(info["grasp_event"] or (not scene.obs["holding"][0] and obs["holding"][0]))
                replay.add_real(state, action, reward, encode(obs, head_geometry=args.head_geometry), terminated,
                                grasp_success=grasp_success)
                if keep > 0:
                    after = donor_frame(env, obs)
                    after["_step_duration"] = info["step_duration"]
                    scene.episode.append((before, action.copy(), after))
                scene.legal_grasp |= grasp_success
                scene.measure(obs)
                scene.obs = obs
                episode_return += reward
                ended = terminated or truncated
                if ended:
                    episodes += 1
                if ended and args.synthetic:
                    paths = []
                    finish_hindsight(scene, steps, args, paths, counts, her_log, episode_number=episodes,
                                     keep_probability=keep, admit_path=replay.add_hindsight_path)
                    her_transitions += sum(map(len, paths))
                if len(replay) >= args.batch_size:
                    if use_per:
                        batch, sampled_her, indices, weights = replay.sample_prioritized(args.batch_size, args.per_beta, device)
                        actor_loss, critic_loss, td_errors = agent.update_with_td_errors(batch, weights)
                        replay.update_priorities(indices, td_errors)
                        per_updates += 1
                    else:
                        batch, sampled_her = replay.sample(args.batch_size, device)
                        actor_loss, critic_loss = agent.update(batch)
                    if not math.isfinite(actor_loss) or not math.isfinite(critic_loss):
                        raise FloatingPointError(f"Nonfinite DDPG loss at step {steps}")
                    her_draws += sampled_her
                    total_her_draws += sampled_her
                    updates += 1
                if ended:
                    events = {"reached": bool(scene.reached), "contacted": bool(scene.contacted),
                              "grasped": scene.legal_grasp, "lifted": bool(scene.lifted), "placed": bool(info["place_event"])}
                    for name, occurred in events.items():
                        natural[name] += occurred
                    milestones = {name: counts[f"her_ppo_{name}_trajectories"] for name in stages}
                    row = {"steps": steps, "episode": episodes, "reset_seed": scene.seed, "events": events,
                           "episode_return": episode_return, "timeout": bool(info["timeout"]),
                           "natural_totals": natural, "updates": updates, "actor_loss": actor_loss, "critic_loss": critic_loss,
                           "her_keep_probability": keep, "her_draws_this_episode": her_draws,
                           "replay_mode": "per" if use_per else "uniform", "per_updates": per_updates,
                           "replay": replay_composition(replay), "her_replay_quota_skipped": counts["her_replay_quota_skipped"],
                           "total_her_draws": total_her_draws, "her_replay_stages": milestones,
                           "her_transitions_added": her_transitions, "elapsed_s": round(time.monotonic() - start_time, 2)}
                    progress.write(json.dumps(row, allow_nan=False) + "\n")
                    print(f"{steps}/{args.steps} steps, natural grasps/places/episodes "
                          f"{natural['grasped']}/{natural['placed']}/{episodes}, "
                          f"HER replay {'/'.join(stages)} {'/'.join(str(milestones[s]) for s in stages)}, "
                          f"HER draws this episode {her_draws}, replay {row['replay_mode']}, "
                          f"HER in buffer {replay.her_size}/{len(replay)} ({row['replay']['her_fraction']:.1%})", flush=True)
                    episode_return, her_draws = 0.0, 0
                    noise.reset()
                    if steps < args.steps:
                        scene.reset()
                if steps % args.checkpoint_every == 0:
                    save_checkpoint(args.out / "checkpoint.pt", agent, steps, episodes)
        save_checkpoint(args.out / "final.pt", agent, steps, episodes)
        write_json(args.out / "status.json", {"status": "complete", "steps": steps, "episodes": episodes, "updates": updates,
                   "natural_totals": natural, "her_transitions_added": her_transitions, "total_her_draws": total_her_draws,
                   "per_updates": per_updates, "replay": replay_composition(replay),
                   "her_replay_quota_skipped": counts["her_replay_quota_skipped"]})
    except BaseException as exc:
        write_json(args.out / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   "steps": steps, "episodes": episodes, "updates": updates, "error": repr(exc)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward", choices=("sparse", "dense"), default="sparse")
    parser.add_argument("--head-geometry", choices=tuple(HEAD_GEOMETRY_DIMS), default="both",
                        help="Relative position and/or orientation features concatenated at the action head.")
    parser.add_argument("--synthetic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--her-keep-probability", "--her-max-probability", type=float, default=1.0,
                        help="Fixed probability of retaining each verified HER path before generation stops.")
    parser.add_argument("--her-generation-episodes", "--her-anneal-episodes", type=int, default=HER_GENERATION_EPISODES,
                        help="Generate HER through this real episode, inclusive. Use 0 to disable generation.")
    parser.add_argument("--steps", type=int, default=409600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--max-her-fraction", type=float, default=DEFAULT_MAX_HER_FRACTION,
                        help="Maximum fraction of currently stored transitions that may be synthetic (default: %(default)s).")
    parser.add_argument("--per-alpha", type=float, default=0.6, help="Exponent on absolute TD error after the HER cutoff.")
    parser.add_argument("--per-beta", type=float, default=0.4, help="Fixed exponent for PER importance weights.")
    parser.add_argument("--per-epsilon", type=float, default=1e-6, help="Positive offset added to absolute TD error.")
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--noise-sigma", type=float, default=0.2, help="OU noise scale in units of the legal half-range.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--render", action="store_true", help="Show the training environment in PyBullet.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=10000, help="Real steps between checkpoints.")
    for field in fields(RewardWeights):
        parser.add_argument("--weight-" + field.name, type=float, default=getattr(DEFAULT_WEIGHTS, field.name))
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv or ["--render"])
    if not args.device.startswith("cuda"):
        parser.error("Training requires a CUDA device.")
    if args.seed < 0 or args.her_generation_episodes < 0 or min(args.steps, args.batch_size, args.buffer_size, args.checkpoint_every) < 1:
        parser.error("Use positive training counts and a nonnegative seed and HER generation limit.")
    if args.batch_size > args.buffer_size:
        parser.error("--batch-size exceeds --buffer-size.")
    if not 0 <= args.max_her_fraction <= 1:
        parser.error("--max-her-fraction must be in [0, 1].")
    if not 0 <= args.per_alpha <= 1 or not 0 <= args.per_beta <= 1 or not 0 < args.per_epsilon < math.inf:
        parser.error("Use PER alpha and beta in [0, 1] and a finite positive epsilon.")
    if not 0 <= args.her_keep_probability <= 1 or not 0 <= args.gamma <= 1 or not 0 < args.tau <= 1:
        parser.error("Use probabilities and gamma in [0, 1], and tau in (0, 1].")
    if not all(math.isfinite(x) and x > 0 for x in (args.actor_lr, args.critic_lr)) or not 0 <= args.noise_sigma < math.inf:
        parser.error("Use finite positive learning rates and finite nonnegative noise.")
    if args.out is None:
        runs_dir = HERE / "runs"
        runs_dir.mkdir(exist_ok=True)
        args.out = Path(mkdtemp(prefix=f"ddpg_{args.reward}_s{args.seed}_", dir=runs_dir))
    else:
        args.out = args.out.resolve()
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error("--out must be a new or empty directory.")
        args.out.mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
