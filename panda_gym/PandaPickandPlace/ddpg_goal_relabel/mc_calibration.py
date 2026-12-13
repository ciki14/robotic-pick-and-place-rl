"""Calibrate action values with complete, counterfactual PyBullet rollouts."""

from contextlib import ExitStack, closing
from copy import deepcopy
from dataclasses import dataclass, fields

import numpy as np
import torch

from ddpg_goal_relabel.pick_demo import scripted_pick_action
from goal_relabel_trial.action_bounds import action_bounds, bounds_numpy
from goal_relabel_trial.object_observation import make_env
from goal_relabel_trial.relative_geometry import HEAD_GEOMETRY_DIMS
from goal_relabel_trial.train import ACTION_DIM, STATE_DIM, Scene, encode


_HOLDOUT_BASE = 3_900_000_000
_SEED_STRIDE = 97


def heldout_seeds(count=4):
    """Reserved reset seeds, spaced apart because Scene skips initially solved resets."""
    if count < 0:
        raise ValueError("The number of held-out seeds must be nonnegative.")
    return tuple(_HOLDOUT_BASE + _SEED_STRIDE * i for i in range(count))


@dataclass(frozen=True)
class MCBatch:
    states: np.ndarray
    actions: np.ndarray
    returns: np.ndarray
    groups: np.ndarray
    action_kinds: np.ndarray


def concat_mc_batches(batches):
    """Combine batches with the same input layout, including zero-row batches."""
    batches = list(batches)
    if not batches:
        raise ValueError("At least one MC batch is needed to determine the input layout.")
    return MCBatch(*(np.concatenate([getattr(b, f.name) for b in batches]) for f in fields(MCBatch)))


def _fixed_prefix_action(obs, index):
    # Keep evaluation states fixed as the learner changes. Include both near-grasp
    # poses and poses toward a workspace face at nonzero evaluation steps.
    h = obs["observation"]
    if (index // 2) % 2 == 0:
        if not obs["holding"][0]:
            return scripted_pick_action(obs)
        desired = [0., 0., .4, -1.]
    else:
        desired = [.5, -.5, .25, 0.]
    return np.clip(np.asarray(desired, dtype=np.float32), *bounds_numpy(h[:3], h[6]))


def _alternatives(actor, state, obs, seed, step):
    action = actor(state)
    lo, hi = action_bounds(state)
    base, low, high = (v.cpu().numpy() for v in (action, lo, hi))
    target = obs["desired_goal"] if obs["holding"][0] else obs["achieved_goal"]
    origin = obs["achieved_goal"] if obs["holding"][0] else obs["observation"][:3]
    delta = target - origin
    toward = base.copy()
    toward[:3] = delta / max(.05, np.linalg.norm(delta))
    jitter = np.random.default_rng([seed, step, 6721]).uniform(-.25, .25, size=ACTION_DIM)
    options = [("actor", base), ("close", np.append(base[:3], low[3])),
               ("stationary_close", np.array([0., 0., 0., low[3]])),
               ("open", np.append(base[:3], high[3])), ("toward", toward),
               ("perturb", base + (high - low) * jitter)]
    distinct = []
    for kind, proposed in options:
        cmd = np.clip(proposed, low, high).astype(np.float32)
        if not any(np.allclose(cmd, previous, atol=1e-6, rtol=0.) for _, previous in distinct):
            distinct.append((kind, cmd))
    return distinct


def _reset(env, seed, aligned):
    return Scene(env, seed, 1, aligned_start_probability=float(aligned)).obs


def _rollouts(envs, actor, device, head_geometry, gamma, actions):
    """Execute each first command and follow the same frozen policy to a real end."""
    live = list(range(len(actions)))
    returns = np.zeros(len(live), dtype=np.float64)
    discount = 1.
    while live:
        continuing, states = [], []
        for i, action in zip(live, actions):
            obs, reward, terminated, truncated, _ = envs[i].step(action)
            returns[i] += discount * reward
            if not (terminated or truncated):
                continuing.append(i)
                states.append(encode(obs, head_geometry=head_geometry))
        live = continuing
        if live:
            # Use the same one-state forward shape as DDPG.act. A batched GEMM
            # can round differently, changing contact events several steps later.
            inputs = torch.as_tensor(np.stack(states), device=device)
            actions = torch.stack([actor(state) for state in inputs]).cpu().numpy()
            discount *= gamma
    return returns


@torch.inference_mode()
def collect_mc_batch(actor, *, seeds, gamma, env_id, weights, episode_horizon, release_penalty_mode,
                     head_geometry, state_steps=(0,), prefixes=None, aligned_seeds=(), goal_tolerance=None):
    """Collect real G(s,a) for distinct first actions, followed by the frozen deterministic actor.

    Steps count actions since reset. Ordinary training prefixes use the supplied actor.
    Reserved held-out seeds use a fixed controller for their prefixes. An explicit
    seed-to-actions mapping overrides either prefix; unreachable terminal states are skipped.
    """
    steps = sorted(set(state_steps))
    if not 0 <= gamma <= 1 or any(step < 0 or step >= episode_horizon for step in steps):
        raise ValueError("MC requires gamma in [0,1] and state steps inside the episode horizon.")
    actor = deepcopy(actor).eval()
    device = next(actor.parameters()).device
    aligned_seeds = set(aligned_seeds)
    prefixes = {} if prefixes is None else prefixes
    width = STATE_DIM + HEAD_GEOMETRY_DIMS[head_geometry]
    states, actions, returns, groups, kinds = [], [], [], [], []
    with ExitStack() as stack:
        def direct_env():
            return stack.enter_context(closing(make_env(env_id, weights=weights, episode_horizon=episode_horizon,
                                                        release_penalty_mode=release_penalty_mode,
                                                        goal_tolerance=goal_tolerance)))

        planner, clients = direct_env(), []
        for seed in seeds:
            aligned = seed in aligned_seeds
            prescribed = prefixes.get(seed)
            if prescribed is not None and steps and len(prescribed) < steps[-1]:
                raise ValueError(f"Recorded actions for seed {seed} do not reach step {steps[-1]}.")
            reserved = seed >= _HOLDOUT_BASE and (seed - _HOLDOUT_BASE) % _SEED_STRIDE == 0
            obs, prefix = _reset(planner, seed, aligned), []
            for step in range(steps[-1] + 1 if steps else 0):
                state = encode(obs, head_geometry=head_geometry)
                tensor = torch.as_tensor(state, device=device)
                if step in steps:
                    options = _alternatives(actor, tensor, obs, seed, step)
                    for i in range(len(options)):
                        if i == len(clients):
                            clients.append(direct_env())
                        other = _reset(clients[i], seed, aligned)
                        for cmd in prefix:
                            other, _, ended, truncated, _ = clients[i].step(cmd)
                            if ended or truncated:
                                raise RuntimeError("MC source ended early while replaying its action prefix.")
                        if any(not np.array_equal(other[k], v) for k, v in obs.items()):
                            raise RuntimeError(f"MC could not reproduce state at seed {seed}, step {step}.")
                    cmds = [cmd for _, cmd in options]
                    outcomes = _rollouts(clients, actor, device, head_geometry, gamma, cmds)
                    states.extend([state] * len(cmds))
                    actions.extend(cmds)
                    returns.extend(outcomes)
                    groups.extend([seed * (episode_horizon + 1) + step] * len(cmds))
                    kinds.extend(name for name, _ in options)
                if step == steps[-1]:
                    break
                if prescribed is not None:
                    cmd = prescribed[step]
                elif reserved:
                    cmd = _fixed_prefix_action(obs, (seed - _HOLDOUT_BASE) // _SEED_STRIDE)
                else:
                    cmd = actor(tensor).cpu().numpy()
                prefix.append(cmd)
                obs, _, ended, truncated, _ = planner.step(cmd)
                if ended or truncated:
                    break
    return MCBatch(np.asarray(states, dtype=np.float32).reshape(-1, width),
                   np.asarray(actions, dtype=np.float32).reshape(-1, ACTION_DIM),
                   np.asarray(returns, dtype=np.float32), np.asarray(groups, dtype=np.int64),
                   np.asarray(kinds, dtype=str))


def _scores(values, batch, tie_tolerance):
    actual = np.asarray(batch.returns, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(actual) != len(values) or not np.isfinite(values).all() or not np.isfinite(actual).all():
        raise ValueError("Each finite MC return needs one finite Q prediction.")
    errors = values - actual
    pairs = correct = return_ties = prediction_ties = 0
    group_scores = []
    for group in np.unique(batch.groups):
        rows = np.flatnonzero(batch.groups == group)
        left, right = np.triu_indices(len(rows), k=1)
        a, b = rows[left], rows[right]
        dg, dq = actual[a] - actual[b], values[a] - values[b]
        comparable = np.abs(dg) > tie_tolerance
        tied = np.abs(dq) <= tie_tolerance
        wins = np.count_nonzero(comparable & ~tied & (np.sign(dg) == np.sign(dq)))
        n = np.count_nonzero(comparable)
        return_ties += int(len(dg) - n)
        prediction_ties += int(np.count_nonzero(comparable & tied))
        pairs += int(n)
        correct += int(wins)
        if n:
            group_scores.append(wins / n)
    return {"samples": len(actual), "states": len(np.unique(batch.groups)),
            "mae": float(np.mean(abs(errors))) if len(errors) else None,
            "rmse": float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None,
            "bias": float(np.mean(errors)) if len(errors) else None,
            "ranking_accuracy": float(np.mean(group_scores)) if group_scores else None,
            "ranking_pairs": pairs, "ranking_correct": correct, "return_ties": return_ties,
            "prediction_ties": prediction_ties, "ranked_states": len(group_scores)}


@torch.inference_mode()
def evaluate_mc(critic, batch, *, tie_tolerance=1e-6):
    """Evaluate absolute calibration and macro-average within-state ranking.

    Tied returns are excluded. Tied predictions score zero on comparable pairs.
    A TD3 object or its bound predict_q returns per-head and conservative scores.
    """
    if not np.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("Ranking tie tolerance must be nonnegative and finite.")
    owner = getattr(critic, "__self__", critic)
    predict = getattr(critic, "predict_q", critic)
    device = owner.device if hasattr(owner, "device") else next(owner.parameters()).device
    q = predict(torch.as_tensor(batch.states, device=device), torch.as_tensor(batch.actions, device=device))
    if isinstance(q, tuple):
        first, second = (v.detach().cpu().numpy() for v in q)
        conservative = _scores(np.minimum(first, second), batch, tie_tolerance)
        return {**conservative, "q1": _scores(first, batch, tie_tolerance),
                "q2": _scores(second, batch, tie_tolerance), "min": conservative}
    return _scores(q.detach().cpu().numpy(), batch, tie_tolerance)
