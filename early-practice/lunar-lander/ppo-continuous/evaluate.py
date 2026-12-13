"""Evaluate a frozen continuous LunarLander PPO actor on a fixed set of resets."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn


DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "policy_model.pth"
ENV_IDS = ("LunarLander-v2", "LunarLander-v3")


class PiNetwork(nn.Module):
    """Keep the original notebook's architecture and state dictionary keys."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 128)
        self.fc2 = nn.Linear(128, 256)
        self.mean = nn.Linear(256, 2)
        self.log_std = nn.Parameter(torch.zeros(1, 2))

    def forward(self, state):
        hidden = torch.relu(self.fc1(state))
        hidden = torch.sigmoid(self.fc2(hidden))
        return torch.tanh(self.mean(hidden)), self.log_std.exp().expand(state.shape[0], -1)


def outcome(env, terminated):
    """Follow LunarLander's terminal reward precedence, including at the time limit."""
    if not terminated:
        return "timeout"
    if not env.unwrapped.lander.awake:
        return "landed"
    if env.unwrapped.game_over:
        return "crashed"
    return "out_of_bounds"


@torch.inference_mode()
def evaluate(actor, env, *, episodes, seed, sample):
    device = next(actor.parameters()).device
    counts = dict(landed=0, crashed=0, out_of_bounds=0, timeout=0)
    returns = []
    for episode_seed in range(seed, seed + episodes):
        state, _ = env.reset(seed=episode_seed)
        torch.manual_seed(episode_seed)
        score = 0.0
        while True:
            mean, std = actor(torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0))
            action = torch.distributions.Normal(mean[0], std[0]).sample() if sample else mean[0]
            command = np.clip(action.cpu().numpy(), env.action_space.low, env.action_space.high)
            state, reward, terminated, truncated, _ = env.step(command)
            score += float(reward)
            if terminated or truncated:
                counts[outcome(env, terminated)] += 1
                returns.append(score)
                break

    return {
        "env_id": env.spec.id,
        "gymnasium_version": gym.__version__,
        "device": str(device),
        "policy": "sample" if sample else "mean",
        "first_seed": seed,
        "episodes": episodes,
        "mean_return": float(np.mean(returns)),
        "median_return": float(np.median(returns)),
        "score_ge_200": sum(score >= 200 for score in returns),
        **counts,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="Show the simulator window")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Actor state dictionary")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1_000_000, help="First reset and sampling seed")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample", action="store_true", help="Sample Gaussian actions and clip them to the action space")
    parser.add_argument("--env-id", choices=ENV_IDS, help="Defaults to the version registered by Gymnasium")
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.seed < 0:
        parser.error("Use a positive episode count and a nonnegative seed.")
    env_id = args.env_id or next((name for name in ENV_IDS if name in gym.envs.registry), None)
    if env_id not in gym.envs.registry:
        parser.error("Use Gymnasium 0.29.1 for LunarLander-v2 or 1.0.0 for LunarLander-v3.")
    if not args.model.is_file():
        parser.error(f"No actor state dictionary at {args.model}. Supply --model or train the policy first.")
    torch.set_num_threads(1)
    actor = PiNetwork()
    actor.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    actor.to(args.device).eval()
    with closing(gym.make(env_id, continuous=True, gravity=-10.0, enable_wind=False,
                          render_mode="human" if args.render else None)) as env:
        result = evaluate(actor, env, episodes=args.episodes, seed=args.seed, sample=args.sample)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
