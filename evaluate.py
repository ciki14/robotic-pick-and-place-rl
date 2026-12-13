"""Evaluate one frozen TD3 or DDPG checkpoint on unassisted Panda Gym resets."""

import argparse
import json
import math
import sys
from contextlib import closing, contextmanager
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "panda_gym" / "PandaPickandPlace"))
from ddpg_goal_relabel.agent import Actor
from goal_relabel_trial.goal_boundary import GoalBoundary
from goal_relabel_trial.object_observation import make_env
from goal_relabel_trial.reward_rules import RewardWeights
from goal_relabel_trial.train import Scene, encode


@contextmanager
def record_episode(env, frames, delays, *, close_up, boundary):
    """Capture real Bullet substeps in slow motion. Colors affect rendering only."""
    from PIL import Image

    client = env.client
    colors = {"object": (0.06, 0.5, 0.95, 1),
              "table": (0.89, 0.94, 0.98, 1), "plane": (0.49, 0.59, 0.65, 1)}
    for name, color in colors.items():
        client.changeVisualShape(env.sim._bodies_idx[name], -1, rgbaColor=color)
    if close_up:
        camera = dict(target_position=[-0.02, 0.02, 0.1], distance=0.46, yaw=116, pitch=-26)
    else:
        camera = dict(target_position=[-0.14, -0.03, 0.26], distance=0.83, yaw=145, pitch=-10)

    def capture(ms):
        boundary.sync()
        # Supersample the thin boundary so it stays visible in the wide shot.
        rgb = env.sim.render(width=1440, height=840, **camera)
        frames.append(Image.fromarray(rgb).resize((720, 420), Image.Resampling.LANCZOS))
        delays.append(ms)

    step = client.stepSimulation
    count = 0

    def recorded_step():
        nonlocal count
        step()
        count += 1
        if count % 5 == 0:
            capture(50)

    capture(450)
    client.stepSimulation = recorded_step
    try:
        yield
    finally:
        del client.stepSimulation
    capture(850)


@torch.inference_mode()
def rollout(scene, actor, device):
    """Apply the actor at every step without exploration, demonstrations or forced holds."""
    while True:
        state = encode(scene.obs, head_geometry=actor.head_geometry)
        action = actor(torch.as_tensor(state, dtype=torch.float32, device=device))
        obs, _, terminated, truncated, info = scene.env.step(action.cpu().numpy())
        scene.record_events(obs, info)
        scene.obs = obs
        if terminated or truncated:
            return bool(scene.legal_grasp), bool(info["place_event"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to checkpoint.pt or final.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1_000_000, help="First candidate reset seed")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gif", type=Path, help="Record the first two episodes at 5x slow motion")
    parser.add_argument("--goal-tolerance", type=float, help="Override the checkpoint's placement tolerance in metres.")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("Use a positive episode count and a nonnegative seed.")

    torch.set_num_threads(1)
    model = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    trained_tolerance = model.get("goal_tolerance", 0.05)
    tolerance = trained_tolerance if args.goal_tolerance is None else args.goal_tolerance
    if not 0 < tolerance < math.inf:
        parser.error("--goal-tolerance must be a positive finite distance in metres.")
    # Keep the original reset suite when evaluating a stricter tolerance.
    reset_tolerance = max(trained_tolerance, tolerance)
    actor = Actor(head_geometry=model["head_geometry"], actor_use_time=model["actor_use_time"],
                  output_activation=model["output_activation"])
    actor.load_state_dict(model["actor"])
    actor.to(args.device).eval()
    frames, delays = [], []
    grasps = places = 0
    with closing(make_env(weights=RewardWeights(**model["weights"]), episode_horizon=model["episode_horizon"],
                          goal_tolerance=reset_tolerance, release_penalty_mode=model["release_penalty_mode"])) as env:
        task = env.unwrapped.task
        boundary = None
        # Scene skips already solved resets and disables aligned starts by default.
        scene = Scene(env, args.seed, 1)
        for i in range(args.episodes):
            if i:
                task.distance_threshold = reset_tolerance
                scene.reset()
            task.distance_threshold = tolerance
            if args.gif and i < 2:
                if boundary is None:
                    boundary = GoalBoundary(task, scene.obs["object_size"])
                with record_episode(env, frames, delays, close_up=i == 1, boundary=boundary):
                    grasped, placed = rollout(scene, actor, args.device)
            else:
                grasped, placed = rollout(scene, actor, args.device)
            grasps += grasped
            places += placed

    if frames:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=delays, loop=0)
    print(json.dumps(dict(algorithm=model["algorithm"], checkpoint_steps=model["steps"],
                          first_seed=args.seed, last_seed=scene.seed, episodes=args.episodes,
                          goal_tolerance=tolerance, grasps=grasps, placements=places)))


if __name__ == "__main__":
    main()
