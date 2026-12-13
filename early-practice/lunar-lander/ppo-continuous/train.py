"""Continuous LunarLander PPO. Train on CUDA and export notebook-compatible weights."""

import argparse
import json
import math
import os
import time
from contextlib import ExitStack, closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


HERE = Path(__file__).resolve().parent
REWARD_SCALE = 0.05
INPUT_SCALE = (1.5, 1.5, 1.5, 1.5, 2.0, 1.5, 1.0, 1.0)


def layer(n_in, n_out, gain=math.sqrt(2.0)):
    module = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(module.weight, gain)
    nn.init.zeros_(module.bias)
    return module


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = layer(8, 128)
        self.fc2 = layer(128, 256)
        self.mean = layer(256, 2, 0.01)
        self.log_std = nn.Parameter(torch.full((1, 2), -0.55))

    def forward(self, states):
        hidden = self.fc1(states).relu()
        # Center the sigmoid for optimization, then fold this into the exported head.
        hidden = 4 * (self.fc2(hidden).sigmoid() - 0.5)
        return self.mean(hidden).tanh()


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = layer(8, 128)
        self.fc2 = layer(128, 128)
        self.fc3 = layer(128, 1, 1)

    def forward(self, states):
        return self.fc3(self.fc2(self.fc1(states).relu()).relu()).squeeze(-1)


def exported(net):
    """Fold training scales into the original notebook's parameter layout."""
    weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    weights['fc1.weight'] *= torch.tensor(INPUT_SCALE)
    if isinstance(net, Actor):
        weights['mean.bias'] -= 2 * weights['mean.weight'].sum(dim=1)
        weights['mean.weight'] *= 4
    else:
        weights['fc3.weight'] /= REWARD_SCALE
        weights['fc3.bias'] /= REWARD_SCALE
    return weights


def environment(env_id):
    return gym.make(env_id, continuous=True, gravity=-10.0, enable_wind=False)


def save(path, data):
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    os.replace(tmp, path)


def gae(rewards, values, following, done, gamma, lam):
    """On truncation bootstrap the last state, but never cross a reset."""
    delta = rewards + gamma * following - values
    advantages = torch.empty_like(delta)
    carry = 0
    for i in reversed(range(len(delta))):
        carry = delta[i] + gamma * lam * (~done[i]) * carry
        advantages[i] = carry
    return advantages, values + advantages


@torch.inference_mode()
def validate(actor, env, n):
    """Use a separate seed range for model selection, independent of final evaluation."""
    net = Actor()
    net.load_state_dict(actor.state_dict())
    net.eval()
    scores = []
    scale = torch.tensor(INPUT_SCALE)
    for seed in range(500_000, 500_000 + n):
        obs, _ = env.reset(seed=seed)
        total = 0.
        while True:
            action = net(torch.from_numpy(obs) * scale).numpy()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                break
        scores.append(total)
    return float(np.mean(scores)), int(np.count_nonzero(np.array(scores) >= 200))


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA device.")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device('cuda:0')
    rng = np.random.default_rng(args.seed)
    n, t = args.num_envs, args.horizon
    size = n * t
    if min(n, t, args.steps, args.epochs, args.batch_size, args.check_every, args.validation_episodes) <= 0:
        raise ValueError("Counts must be positive.")
    if not (0 < args.gamma <= 1 and 0 <= args.gae_lambda <= 1 and 0 < args.clip < 1 and
            args.target_kl > 0 and args.actor_lr > 0 and args.critic_lr > 0):
        raise ValueError("Check the discount, GAE, clipping, KL and learning rate settings.")
    if size % args.batch_size or args.batch_size < 2:
        raise ValueError("Batch size must divide the rollout and be at least two.")
    rounds = math.ceil(args.steps / size)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    with (out / 'config.json').open('x', encoding='utf8') as fp:
        json.dump({**vars(args), 'gymnasium': gym.__version__, 'torch': torch.__version__}, fp, default=str, indent=2)
    print(f"Continuous PPO on {torch.cuda.get_device_name(device)} | {args.env_id} | {out}", flush=True)
    actor, critic = Actor().to(device), Critic().to(device)
    pi_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr, eps=1e-5)
    v_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, eps=1e-5)
    scale = torch.tensor(INPUT_SCALE, device=device)
    steps = 0
    episodes = 0
    returns = []
    best = -math.inf
    started = time.monotonic()
    with ExitStack() as stack:
        train_log = stack.enter_context((out / 'progress.jsonl').open('x', buffering=1, encoding='utf8'))
        envs = [stack.enter_context(closing(environment(args.env_id))) for _ in range(n)]
        validation = stack.enter_context(closing(environment(args.env_id)))
        obs = np.stack([env.reset(seed=args.seed + j)[0] for j, env in enumerate(envs)])
        ep_returns = np.zeros(n)
        states = np.empty((t, n, 8), np.float32)
        next_states = np.empty_like(states)
        rewards = np.empty((t, n), np.float32)
        done = np.empty((t, n), bool)
        terminal = np.empty_like(done)
        actions = torch.empty((t, n, 2), device=device)
        for iteration in range(1, rounds + 1):
            with torch.no_grad():
                eps = torch.randn((t, n, 2), device=device)
                std = actor.log_std.exp()
                for i in range(t):
                    states[i] = obs
                    mu = actor(torch.as_tensor(obs, device=device) * scale)
                    # Keep the Gaussian sample for PPO. Only clip the command sent to Box2D.
                    actions[i] = mu + std * eps[i]
                    commands = actions[i].clamp(-1, 1).cpu().numpy()
                    for j, env in enumerate(envs):
                        new_obs, reward, term, trunc, _ = env.step(commands[j])
                        next_states[i, j] = new_obs
                        rewards[i, j] = reward
                        done[i, j] = term or trunc
                        terminal[i, j] = term
                        ep_returns[j] += reward
                        if term or trunc:
                            returns.append(float(ep_returns[j]))
                            ep_returns[j] = 0
                            episodes += 1
                            new_obs, _ = env.reset()
                        obs[j] = new_obs
                steps += size
                x = torch.as_tensor(states, device=device) * scale
                after = torch.as_tensor(next_states, device=device) * scale
                values = critic(x)
                following = critic(after).masked_fill(torch.as_tensor(terminal, device=device), 0)
                adv, targets = gae(torch.as_tensor(rewards, device=device) * REWARD_SCALE, values, following,
                                   torch.as_tensor(done, device=device), args.gamma, args.gae_lambda)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                adv, targets = adv.flatten(), targets.flatten()
                x, raw = x.view(-1, 8), actions.view(-1, 2)
                old_lp = Normal(actor(x), std, validate_args=False).log_prob(raw).sum(-1)
            rate = max(0.15, 1 - (iteration - 1) / rounds)
            pi_opt.param_groups[0]['lr'] = args.actor_lr * rate
            v_opt.param_groups[0]['lr'] = args.critic_lr * rate
            for epoch in range(args.epochs):
                kl_epoch = []
                indices = torch.as_tensor(rng.permutation(size), device=device)
                for idx in indices.split(args.batch_size):
                    batch = x[idx]
                    pred = critic(batch)
                    value_loss = (pred - targets[idx]).square().mean()
                    v_opt.zero_grad(set_to_none=True)
                    value_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    v_opt.step()
                    dist = Normal(actor(batch), actor.log_std.exp(), validate_args=False)
                    change = dist.log_prob(raw[idx]).sum(-1) - old_lp[idx]
                    ratio = change.exp()
                    kl_epoch.append(((ratio.detach() - 1) - change.detach()).mean())
                    cap = ratio.clamp(1 - args.clip, 1 + args.clip)
                    policy_loss = -torch.minimum(adv[idx] * ratio, adv[idx] * cap).mean()
                    pi_opt.zero_grad(set_to_none=True)
                    policy_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    pi_opt.step()
                kl = torch.stack(kl_epoch).mean().item()
                if not math.isfinite(kl):
                    raise FloatingPointError(f"Nonfinite KL at step {steps}")
                if kl > args.target_kl:
                    break
            recent = float(np.mean(returns[-100:])) if returns else None
            row = dict(steps=steps, episodes=episodes, last_100=recent, std=actor.log_std.exp().detach().tolist()[0],
                       kl=kl, epochs=epoch+1, seconds=time.monotonic()-started)
            if iteration % args.check_every == 0 or iteration == rounds:
                score, solved = validate(actor, validation, args.validation_episodes)
                row.update(validation_mean=score, validation_ge_200=solved)
                if score > best:
                    best = score
                    save(out / 'policy_model.pth', exported(actor))
                    save(out / 'value_model.pth', exported(critic))
                    (out / 'best.json').write_text(json.dumps(row, indent=2), encoding='utf8')
                save(out / 'last.pt', dict(steps=steps, actor=actor.state_dict(), critic=critic.state_dict(),
                                            pi_optimizer=pi_opt.state_dict(), v_optimizer=v_opt.state_dict()))
            print(json.dumps(row), file=train_log)
            if iteration == 1 or iteration % 5 == 0 or 'validation_mean' in row:
                recent_str = '-' if recent is None else f"{recent:.1f}"
                best_str = f"{best:.1f}" if math.isfinite(best) else "-"
                print(f"{steps:8d} steps | train {recent_str:>7} | best {best_str:>7} | {steps/row['seconds']:.0f} steps/s",
                      flush=True)
            if args.stop_mean and best >= args.stop_mean and recent is not None and recent >= 200:
                break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help="Fresh run directory. Existing logs are never overwritten.")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--env-id', default='LunarLander-v2' if 'LunarLander-v2' in gym.envs.registry else 'LunarLander-v3')
    parser.add_argument('--steps', type=int, default=1_638_400)
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--horizon', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--actor-lr', type=float, default=0.00035)
    parser.add_argument('--critic-lr', type=float, default=0.001)
    parser.add_argument('--gamma', type=float, default=0.995)
    parser.add_argument('--gae-lambda', type=float, default=0.95)
    parser.add_argument('--clip', type=float, default=0.2)
    parser.add_argument('--target-kl', type=float, default=0.02)
    parser.add_argument('--check-every', type=int, default=10)
    parser.add_argument('--validation-episodes', type=int, default=12)
    parser.add_argument('--stop-mean', type=float, default=250.0, help="Validation mean for early stopping, 0 disables.")
    train(parser.parse_args(argv))


if __name__ == '__main__':
    main()
