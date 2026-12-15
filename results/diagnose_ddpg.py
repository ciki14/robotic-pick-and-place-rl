"""Compare DDPG's online critic with returns from the same unassisted rollouts."""

import argparse
import csv
import sys
from contextlib import closing
from itertools import groupby
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
TRACE = HERE / "ddpg-300k-diagnostics.csv"
FIELDS = ("seed", "step", "q_estimate", "reward", "gripper_softsign", "gripper_action",
          "grasp_event", "place_event")
GAMMA = 0.99
NEAR_LIMIT = 0.95


def collect(checkpoint):
    """Run the same 20-scene diagnostic on a local Softsign DDPG checkpoint."""
    import torch

    sys.path.insert(0, str(HERE.parent / "panda_gym" / "PandaPickandPlace"))
    from ddpg_goal_relabel.agent import Actor, Critic
    from goal_relabel_trial.object_observation import make_env
    from goal_relabel_trial.reward_rules import RewardWeights
    from goal_relabel_trial.train import Scene, encode

    torch.set_num_threads(1)
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (model.get("algorithm") != "DDPG" or "critic" not in model
            or model.get("output_activation") != "softsign"):
        raise ValueError("Expected a Softsign DDPG checkpoint with both actor and critic.")
    actor = Actor(head_geometry=model["head_geometry"], actor_use_time=model["actor_use_time"],
                  output_activation="softsign").eval()
    critic = Critic().eval()
    actor.load_state_dict(model["actor"])
    critic.load_state_dict(model["critic"])

    # Earlier 5 cm checkpoints predate the goal_tolerance field.
    tolerance = model.get("goal_tolerance", 0.05)
    print(f"DDPG at {model['steps']:,} steps, tolerance {tolerance:g} m, "
          f"horizon {model['episode_horizon']}")
    rows = []
    with torch.inference_mode(), closing(make_env(
        weights=RewardWeights(**model["weights"]), episode_horizon=model["episode_horizon"],
        goal_tolerance=tolerance, release_penalty_mode=model["release_penalty_mode"],
    )) as env:
        scene = Scene(env, 4_300_000, 1)
        for episode in range(20):
            if episode:
                scene.reset()
            for step in range(model["episode_horizon"]):
                state = encode(scene.obs, head_geometry=actor.head_geometry)
                state = torch.as_tensor(state, dtype=torch.float32)
                action, logits = actor(state, return_logits=True)
                q = float(critic(state, action))
                # Measure the activation before applying state-dependent action bounds.
                signal = float(torch.nn.functional.softsign(logits[3]))
                obs, reward, terminated, truncated, info = env.step(action.numpy())
                grasp = scene.record_events(obs, info)
                scene.obs = obs
                rows.append((scene.seed, step, q, float(reward), signal, float(action[3]),
                             int(grasp), int(info["place_event"])))
                if terminated or truncated:
                    break
    return rows


def summarize(rows):
    initial_q, returns, signals = [], [], []
    grasps = places = 0
    for seed, group in groupby(rows, key=lambda row: row["seed"]):
        episode = list(group)
        if any(int(row["step"]) != t for t, row in enumerate(episode)):
            raise ValueError(f"Expected contiguous steps starting at zero for seed {seed}.")
        initial_q.append(float(episode[0]["q_estimate"]))
        returns.append(sum(GAMMA ** t * float(row["reward"]) for t, row in enumerate(episode)))
        signals.extend(abs(float(row["gripper_softsign"])) for row in episode)
        grasps += any(int(row["grasp_event"]) for row in episode)
        places += any(int(row["place_event"]) for row in episode)
    if not returns:
        raise ValueError("Empty rollout trace.")
    count = sum(x > NEAR_LIMIT for x in signals)
    print(f"{len(returns)} unassisted episodes, {grasps} with a grasp, {places} placements")
    print(f"Median initial Q                 {median(initial_q):+,.2f}")
    print(f"Median return (gamma = {GAMMA})     {median(returns):+,.2f}")
    print(f"Steps with |Softsign| > {NEAR_LIMIT}     {count:,}/{len(signals):,} ({count/len(signals):.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Collect new rollouts from a local DDPG model")
    parser.add_argument("--output", type=Path, help="Save new rollouts to a new CSV file")
    args = parser.parse_args()
    if args.checkpoint is None:
        if args.output:
            parser.error("--output requires --checkpoint")
        with TRACE.open(encoding="utf-8", newline="") as stream:
            summarize(csv.DictReader(stream))
        return

    rows = collect(args.checkpoint)
    summarize(dict(zip(FIELDS, row)) for row in rows)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
