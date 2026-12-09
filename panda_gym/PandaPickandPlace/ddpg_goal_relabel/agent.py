"""Deterministic policy and action-value networks adapted from DDPG with HER.ipynb."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from goal_relabel_trial.action_bounds import action_bounds
from goal_relabel_trial.train import ACTION_DIM, ARM_INIT_GAIN, HIDDEN_SIZES, NEUTRAL_MARGIN, STATE_DIM, SpatialInputs


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        first, second, third = HIDDEN_SIZES
        self.spatial_inputs = SpatialInputs(STATE_DIM, "task")
        self.fc1 = nn.Linear(STATE_DIM, first)
        self.fc2 = nn.Linear(first, second)
        self.fc3 = nn.Linear(second, third)
        self.norm1 = nn.LayerNorm(first)
        self.norm2 = nn.LayerNorm(second)
        self.norm3 = nn.LayerNorm(third)
        self.fc4 = nn.Linear(third, ACTION_DIM)
        for layer in (self.fc1, self.fc2, self.fc3, self.fc4):
            nn.init.kaiming_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.fc4.weight[:3].mul_(ARM_INIT_GAIN)

    def forward(self, state, noise=None):
        x = F.leaky_relu(self.norm1(self.fc1(self.spatial_inputs(state))))
        x = F.leaky_relu(self.norm2(self.fc2(x)))
        x = F.leaky_relu(self.norm3(self.fc3(x)))
        command = torch.tanh(self.fc4(x))
        low, high = action_bounds(state)
        span = high - low
        neutral = torch.zeros_like(low).clamp(low + NEUTRAL_MARGIN * span, high - NEUTRAL_MARGIN * span)
        target = neutral + torch.where(command >= 0, command * (high - neutral), command * (neutral - low))
        if noise is not None:
            target = target + 0.5 * span * noise
        return target.clamp(low, high)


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
        x = torch.cat((self.spatial_inputs(state), action), dim=-1)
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


class DDPG:
    def __init__(self, device, actor_lr, critic_lr, gamma, tau):
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.actor = Actor().to(self.device)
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
        states, actions, rewards, next_states, terminals = batch
        with torch.no_grad():
            next_q = self.target_critic(next_states, self.target_actor(next_states))
            targets = rewards + self.gamma * (~terminals.bool()) * next_q

        critic_loss = F.mse_loss(self.critic(states, actions), targets)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        actor_loss = -self.critic(states, self.actor(states)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)

        with torch.no_grad():
            for online, target in ((self.actor, self.target_actor), (self.critic, self.target_critic)):
                for source_param, target_param in zip(online.parameters(), target.parameters()):
                    target_param.lerp_(source_param, self.tau)
        return actor_loss.item(), critic_loss.item()
