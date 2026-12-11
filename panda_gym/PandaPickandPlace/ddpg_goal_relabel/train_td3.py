"""Train TD3 with physical pick demonstrations, future-place HER and Monte Carlo critic calibration."""

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from ddpg_goal_relabel import train as collector
from goal_relabel_trial.training_resume import load_resume


TD3_DEFAULTS = {
    "policy_delay": 2, "target_noise": 0.2, "noise_clip": 0.5,
    "mc": True, "mc_weight": 1.0, "mc_warmup_updates": 100,
    "mc_refresh_every": 10000, "mc_refresh_updates": 20,
    "mc_train_episodes": 8, "mc_eval_episodes": 8, "mc_state_steps": [0, 25, 60],
    "warm_start_ddpg": None,
}
DEFAULTS = {**collector.DEFAULTS, **TD3_DEFAULTS}


def add_arguments(parser):
    parser.add_argument("--warm-start-ddpg", help="Start a new TD3 run using a DDPG run's actor and replay.")
    parser.add_argument("--policy-delay", type=int, help="TD critic updates per actor and target update.")
    parser.add_argument("--target-noise", type=float, help="Target smoothing deviation in legal action half-ranges.")
    parser.add_argument("--noise-clip", type=float, help="Target smoothing clip in legal action half-ranges.")
    parser.add_argument("--mc", action=argparse.BooleanOptionalAction, help="Calibrate critics on simulated returns.")
    parser.add_argument("--mc-weight", type=float, help="Weight of the two critics' empirical-return regression loss.")
    parser.add_argument("--mc-warmup-updates", type=int, help="Critic-only minibatches before online TD3 starts.")
    parser.add_argument("--mc-refresh-every", type=int, help="Real collection steps between calibrations. 0 disables refresh.")
    parser.add_argument("--mc-refresh-updates", type=int, help="Critic-only minibatches on each fresh calibration batch.")
    parser.add_argument("--mc-train-episodes", type=int, help="New independent fitting seeds per calibration round.")
    parser.add_argument("--mc-eval-episodes", type=int, help="Fixed held-out seeds per round. 0 disables evaluation.")
    parser.add_argument("--mc-state-steps", type=int, nargs="+", help="Zero-based branch steps before the horizon.")
    parser.set_defaults(**TD3_DEFAULTS)


def validate_arguments(parser, args, argv):
    if args.resume and any(word.split("=")[0] == "--warm-start-ddpg" for word in argv):
        parser.error("--warm-start-ddpg initializes a fresh run and cannot be combined with --resume.")
    if args.warm_start_ddpg and not args.resume:
        source = Path(args.warm_start_ddpg).resolve()
        if not (source / "training_state.pt").is_file() or not (source / "config.json").is_file():
            parser.error("--warm-start-ddpg needs a DDPG run directory with training_state.pt and config.json.")
        if args.out and source == Path(args.out).resolve():
            parser.error("--out must be a separate new TD3 output directory.")
        args.warm_start_ddpg = str(source)
    if args.policy_delay < 1:
        parser.error("--policy-delay must be a positive integer.")
    if any(not math.isfinite(x) or x < 0 for x in (args.target_noise, args.noise_clip, args.mc_weight)):
        parser.error("Use nonnegative finite target noise, noise clipping and MC weight.")
    if min(args.mc_warmup_updates, args.mc_refresh_every, args.mc_refresh_updates, args.mc_eval_episodes) < 0:
        parser.error("MC update counts, refresh interval and evaluation episode count must be nonnegative.")
    if args.mc_train_episodes < 1 or not args.mc_state_steps or min(args.mc_state_steps) < 0:
        parser.error("MC needs a positive training seed count and nonnegative branch steps.")
    if args.mc and min(args.mc_state_steps) >= args.episode_horizon:
        parser.error("At least one MC branch step must be below --episode-horizon.")


def import_ddpg(args, agent, replay):
    """Import compatible physical experience into a fresh experiment with uniform initial PER priorities."""
    source = Path(args.warm_start_ddpg)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config.get("algorithm") != "DDPG":
        raise ValueError(f"{source} is not a DDPG run.")
    required = {"head_geometry": args.head_geometry, "reward": args.reward,
                "episode_horizon": args.episode_horizon, "release_penalty_mode": args.release_penalty_mode,
                "weights": asdict(args.weights), "observation_layout": collector.INPUT_LAYOUT,
                "state_dim": collector.STATE_DIM, "buffer_size": args.buffer_size}
    for key, value in required.items():
        if config.get(key) != value:
            raise ValueError(f"DDPG replay {key} {config.get(key)!r} does not match TD3 {value!r}.")
    saved = load_resume(source, "DDPG")
    state = saved["replay"]
    count = len(state["active"])
    her = count - len(state["real_fifo"])
    if her > args.max_her_fraction * count + 1e-8:
        raise ValueError("Imported replay exceeds the configured maximum HER fraction.")
    agent.actor.load_state_dict(saved["agent"]["actor"])
    agent.target_actor.load_state_dict(agent.actor.state_dict())
    state["priorities"] = np.ones(count, dtype=np.float64)
    state["max_priority"] = 1.0
    state["rng"] = replay.rng.bit_generator.state
    for name in ("her_paths_evicted", "real_grasp_evictions", "her_paths_rejected_by_cap",
                 "demo_evictions", "demo_replaced_by_real_grasp", "demo_replaced_by_her",
                 "real_rejected_by_protection", "demo_rejected_by_protection"):
        state[name] = 0
    replay.load_state_dict(state)
    return int(saved["steps"])


class Calibration:
    """A resumable initial warm-up and scheduled refresh, using a separate simulator and RNG."""

    def __init__(self, args, env_id, saved):
        self.args = args
        self.env_id = env_id
        self.state = saved["mc"] if saved is not None else {
            "last_step": None, "rounds": 0, "updates": 0, "pending": None,
        }

    def due(self, step):
        if self.state["pending"] is not None:
            return True
        if self.state["last_step"] == step:
            return False
        return step == 0 or bool(self.args.mc_refresh_every and step % self.args.mc_refresh_every == 0)

    def advance(self, step, agent, log, stop):
        from ddpg_goal_relabel.mc_calibration import (
            MCBatch, collect_mc_batch, concat_mc_batches, evaluate_mc, heldout_seeds,
        )

        args = self.args
        warmup = step == 0
        updates = args.mc_warmup_updates if warmup else args.mc_refresh_updates
        if not args.mc_weight:
            updates = 0
        pending = self.state["pending"]
        if pending is None:
            pending = {"step": step, "fit": [], "heldout": [], "completed": 0, "last_loss": None}
            self.state["pending"] = pending
        if pending["step"] != step:
            raise ValueError("The pending calibration belongs to a different training step.")
        branch_steps = tuple(sorted({s for s in args.mc_state_steps if s < args.episode_horizon}))
        seed_rng = np.random.default_rng([args.seed, self.state["rounds"], 817731])
        fit_seeds = (1_000_000_000 + seed_rng.choice(1_000_000_000, size=args.mc_train_episodes,
                                                    replace=False)) if updates else ()
        eval_seeds = heldout_seeds(args.mc_eval_episodes) if args.mc_eval_episodes else ()
        phase = "warmup" if warmup else "refresh"
        print(f"MC {phase} at real step {step}, collecting {len(fit_seeds)} fit seeds and "
              f"{len(eval_seeds)} held-out seeds in separate simulations.", flush=True)
        batches = {}
        for kind, seeds in (("fit", fit_seeds), ("heldout", eval_seeds)):
            samples = pending[kind]
            for i in range(len(samples), len(seeds)):
                if stop.requested:
                    return
                seed = int(seeds[i])
                data = collect_mc_batch(agent.actor, seeds=(seed,), aligned_seeds=(seed,) if i % 2 else (),
                                        gamma=args.gamma, env_id=self.env_id, weights=args.weights,
                                        episode_horizon=args.episode_horizon, release_penalty_mode=args.release_penalty_mode,
                                        head_geometry=args.head_geometry, state_steps=branch_steps)
                samples.append(asdict(data))
            if samples:
                batches[kind] = concat_mc_batches([MCBatch(**sample) for sample in samples])
        fit = batches.get("fit")
        heldout = batches.get("heldout")
        if "before" not in pending:
            pending["before"] = evaluate_mc(agent, heldout) if heldout is not None else None
        if fit is not None and len(fit.returns):
            while pending["completed"] < updates:
                if stop.requested:
                    return
                rng = np.random.default_rng([args.seed, step, pending["completed"], 817732])
                size = min(args.batch_size, len(fit.returns))
                ix = rng.choice(len(fit.returns), size=size, replace=False)
                loss = agent.update_mc(fit.states[ix], fit.actions[ix], fit.returns[ix], weight=args.mc_weight)
                if not math.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite MC critic loss at online step {step}.")
                pending["last_loss"] = loss
                pending["completed"] += 1
                self.state["updates"] += 1
        if warmup and pending["completed"]:
            agent.target_critic.load_state_dict(agent.critic.state_dict())
            agent.target_critic2.load_state_dict(agent.critic2.state_dict())
        report = {"step": step, "phase": phase,
                  "updates": pending["completed"], "fit_samples": len(fit.returns) if fit is not None else 0,
                  "heldout_samples": len(heldout.returns) if heldout is not None else 0,
                  "loss": pending["last_loss"], "before": pending["before"],
                  "after": evaluate_mc(agent, heldout) if heldout is not None else None}
        log.write(json.dumps(report, allow_nan=False) + "\n")
        self.state.update(last_step=step, rounds=self.state["rounds"] + 1, pending=None)
        score = report["after"]
        metrics = ""
        if score is not None:
            mae, accuracy = score["mae"], score["ranking_accuracy"]
            metrics = (f" Held-out MAE {mae:.3f}." if mae is not None else " Held-out MAE unavailable.")
            if accuracy is not None:
                metrics += f" Within-state ranking accuracy {accuracy:.1%} ({score['ranking_pairs']} pairs)."
        print(f"Finished MC {phase} with {report['fit_samples']} fit samples, "
              f"{report['heldout_samples']} held out, {report['updates']} critic-only updates.{metrics}", flush=True)


def main(argv=None):
    collector.main(argv, algorithm="TD3")


if __name__ == "__main__":
    main()
