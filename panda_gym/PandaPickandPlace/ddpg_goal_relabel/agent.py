"""Deterministic policy and action-value networks adapted from DDPG with HER.ipynb."""

from copy import deepcopy
from math import isfinite

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from goal_relabel_trial.action_bounds import action_bounds
from goal_relabel_trial.relative_geometry import HEAD_GEOMETRY_DIMS
from goal_relabel_trial.reward_rules import OFF_TARGET_RELEASE, RewardWeights
from goal_relabel_trial.train import ACTION_DIM, ARM_INIT_GAIN, HIDDEN_SIZES, NEUTRAL_MARGIN, STATE_DIM, SpatialInputs


DEFAULT_ACTOR_LOGIT_L2 = 1e-3
OUTPUT_ACTIVATIONS = ("tanh", "softsign")
DEFAULT_OUTPUT_ACTIVATION = "softsign"


class Actor(nn.Module):
    def __init__(self, head_geometry="none", *, output_activation=DEFAULT_OUTPUT_ACTIVATION, actor_use_time=False):
        super().__init__()
        if output_activation not in OUTPUT_ACTIVATIONS:
            raise ValueError(f"Unknown actor output activation {output_activation!r}. Expected one of {OUTPUT_ACTIVATIONS}.")
        self.output_activation = output_activation
        self.head_geometry = head_geometry
        self.encoded_dim = STATE_DIM + HEAD_GEOMETRY_DIMS[head_geometry]
        first, second, third = HIDDEN_SIZES
        self.spatial_inputs = SpatialInputs(STATE_DIM, "task")
        self.actor_use_time = actor_use_time
        if not actor_use_time:
            # encode() puts progress last in the base state, before optional head geometry.
            # Mask only the actor's copy so replay and critic inputs keep the real clock.
            self.spatial_inputs.multiplier[STATE_DIM - 1] = 0.
        self.fc1 = nn.Linear(STATE_DIM, first)
        self.fc2 = nn.Linear(first, second)
        self.fc3 = nn.Linear(second, third)
        self.norm1 = nn.LayerNorm(first)
        self.norm2 = nn.LayerNorm(second)
        self.norm3 = nn.LayerNorm(third)
        self.fc4 = nn.Linear(third + HEAD_GEOMETRY_DIMS[head_geometry], ACTION_DIM)
        for layer in (self.fc1, self.fc2, self.fc3, self.fc4):
            nn.init.kaiming_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.fc4.weight[:3].mul_(ARM_INIT_GAIN)

    def forward(self, state, noise=None, *, return_logits=False):
        if state.shape[-1] != self.encoded_dim:
            raise ValueError(f"Expected {self.encoded_dim} encoded inputs for head_geometry={self.head_geometry}")
        x = F.leaky_relu(self.norm1(self.fc1(self.spatial_inputs(state[..., :STATE_DIM]))))
        x = F.leaky_relu(self.norm2(self.fc2(x)))
        x = F.leaky_relu(self.norm3(self.fc3(x)))
        if self.head_geometry != "none":
            x = torch.cat((x, state[..., STATE_DIM:]), dim=-1)
        logits = self.fc4(x)
        command = torch.tanh(logits) if self.output_activation == "tanh" else F.softsign(logits)
        low, high = action_bounds(state)
        span = high - low
        neutral = torch.zeros_like(low).clamp(low + NEUTRAL_MARGIN * span, high - NEUTRAL_MARGIN * span)
        target = neutral + torch.where(command >= 0, command * (high - neutral), command * (neutral - low))
        if noise is not None:
            target = target + 0.5 * span * noise
        action = target.clamp(low, high)
        return (action, logits) if return_logits else action


def load_actor(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("algorithm") not in {"DDPG", "TD3"}:
        raise ValueError(f"Expected a DDPG or TD3 checkpoint in {path}")
    actor = Actor(head_geometry=checkpoint.get("head_geometry", "none"),
                  actor_use_time=checkpoint.get("actor_use_time", True),
                  output_activation=checkpoint.get("output_activation", "tanh")).to(device)
    actor.load_state_dict(checkpoint["actor"])
    actor.release_penalty_mode = checkpoint.get("release_penalty_mode", OFF_TARGET_RELEASE)
    actor.goal_tolerance = checkpoint.get("goal_tolerance", 0.05)
    actor.reward_weights = RewardWeights(**checkpoint.get("weights", {}))
    return actor.eval()


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        first, second, third = HIDDEN_SIZES
        self.spatial_inputs = SpatialInputs(STATE_DIM, "task")
        self.fc1 = nn.Linear(STATE_DIM + ACTION_DIM, first)
        self.fc2 = nn.Linear(first, second)
        self.fc3 = nn.Linear(second, third)
        self.fc4 = nn.Linear(third, 1)
        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.kaiming_uniform_(self.fc4.weight, nonlinearity="linear")
        nn.init.zeros_(self.fc4.bias)

    def forward(self, state, action):
        x = torch.cat((self.spatial_inputs(state[..., :STATE_DIM]), action), dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x).squeeze(-1)


class OUNoise:
    """One environment's exploration noise, in units of each action's legal half-range."""

    def __init__(self, seed, sigma=0.2, theta=0.15):
        self.rng = np.random.default_rng(seed)
        self.sigma = sigma
        self.theta = theta
        self.state = np.zeros(ACTION_DIM, dtype=np.float32)

    def reset(self):
        self.state.fill(0)

    def sample(self):
        innovation = self.rng.standard_normal(ACTION_DIM, dtype=np.float32)
        self.state += -self.theta * self.state + self.sigma * innovation
        return self.state.copy()

    def scaled_sample(self, sigma):
        """Scale the entire correlated sample, leaving the saved OU state in its original units."""
        sample = self.sample()
        if self.sigma == 0:
            return np.zeros_like(sample)
        return sample * (sigma / self.sigma)


class DDPG:
    def __init__(self, device, actor_lr, critic_lr, gamma, tau, *, head_geometry="none",
                 output_activation=DEFAULT_OUTPUT_ACTIVATION, actor_use_time=False,
                 actor_logit_l2=DEFAULT_ACTOR_LOGIT_L2):
        if not isfinite(actor_logit_l2) or actor_logit_l2 < 0:
            raise ValueError("actor_logit_l2 must be finite and nonnegative.")
        self.actor_logit_l2 = actor_logit_l2
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.actor = Actor(head_geometry=head_geometry, output_activation=output_activation,
                           actor_use_time=actor_use_time).to(self.device)
        self.critic = Critic().to(self.device)
        self.target_actor = deepcopy(self.actor).eval().requires_grad_(False)
        self.target_critic = deepcopy(self.critic).eval().requires_grad_(False)
        self.actor_optimizer = torch.optim.AdamW(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), lr=critic_lr)

    @torch.no_grad()
    def act(self, state, noise=None):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if noise is not None:
            noise = torch.as_tensor(noise, dtype=torch.float32, device=self.device)
        return self.actor(state, noise).cpu().numpy()

    def update(self, batch):
        actor_loss, critic_loss, _ = self.update_with_td_errors(batch)
        return actor_loss, critic_loss

    def _actor_loss(self, states, importance_weights):
        # Penalize the raw outputs so the restoring gradient bypasses Softsign or tanh saturation.
        actions, logits = self.actor(states, return_logits=True)
        loss = -self.critic(states, actions)
        if self.actor_logit_l2:
            loss = loss + self.actor_logit_l2 * logits.square().sum(dim=-1)
        if importance_weights is not None:
            loss = loss * importance_weights.reshape_as(loss)
        return loss.mean()

    def update_with_td_errors(self, batch, importance_weights=None):
        """Return pre-update absolute TD errors for refreshing replay priorities."""
        states, actions, rewards, next_states, terminals = batch
        with torch.no_grad():
            next_q = self.target_critic(next_states, self.target_actor(next_states))
            targets = rewards + self.gamma * (~terminals.bool()) * next_q

        td_errors = targets - self.critic(states, actions)
        weights = 1.0 if importance_weights is None else importance_weights
        critic_loss = (weights * td_errors.square()).mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        actor_loss = self._actor_loss(states, importance_weights)
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)

        with torch.no_grad():
            for online, target in ((self.actor, self.target_actor), (self.critic, self.target_critic)):
                for source_param, target_param in zip(online.parameters(), target.parameters()):
                    target_param.lerp_(source_param, self.tau)
        return actor_loss.item(), critic_loss.item(), td_errors.detach().abs()
