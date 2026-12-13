"""TD3 with bounded Panda actions and optional critic calibration from complete returns."""

from copy import deepcopy
from math import isfinite
from numbers import Integral

import torch

from ddpg_goal_relabel.agent import DEFAULT_ACTOR_LOGIT_L2, Critic, DDPG
from goal_relabel_trial.train import ACTION_DIM


class TD3(DDPG):
    NETWORKS = ("actor", "critic", "critic2", "target_actor", "target_critic", "target_critic2")
    OPTIMIZERS = ("actor_optimizer", "critic_optimizer", "critic2_optimizer")

    def __init__(self, device, actor_lr, critic_lr, gamma, tau, *, head_geometry="none", policy_delay=2,
                 target_noise=0.2, noise_clip=0.5, output_activation="softsign", actor_use_time=False,
                 actor_logit_l2=DEFAULT_ACTOR_LOGIT_L2):
        if isinstance(policy_delay, bool) or not isinstance(policy_delay, Integral) or policy_delay < 1:
            raise ValueError("policy_delay must be a positive integer.")
        if not all(isfinite(x) and x >= 0 for x in (target_noise, noise_clip)):
            raise ValueError("target_noise and noise_clip must be finite and nonnegative.")
        super().__init__(device, actor_lr, critic_lr, gamma, tau, head_geometry=head_geometry,
                         output_activation=output_activation, actor_use_time=actor_use_time,
                         actor_logit_l2=actor_logit_l2)
        self.critic2 = Critic().to(self.device)
        self.target_critic2 = deepcopy(self.critic2).eval().requires_grad_(False)
        self.critic2_optimizer = torch.optim.AdamW(self.critic2.parameters(), lr=critic_lr)
        self.policy_delay = int(policy_delay)
        self.target_noise = target_noise
        self.noise_clip = noise_clip
        self.td_updates = 0

    def state_dict(self):
        state = {name: getattr(self, name).state_dict() for name in (*self.NETWORKS, *self.OPTIMIZERS)}
        state["td_updates"] = self.td_updates
        return state

    def load_state_dict(self, state):
        for name in (*self.NETWORKS, *self.OPTIMIZERS):
            getattr(self, name).load_state_dict(state[name])
        self.td_updates = int(state["td_updates"])

    @torch.no_grad()
    def predict_q(self, states, actions):
        """Return both online critics' predictions for executed, normalized commands."""
        states = torch.as_tensor(states, device=self.device, dtype=torch.float32)
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
        return self.critic(states, actions), self.critic2(states, actions)

    @torch.no_grad()
    def _td_targets(self, next_states, rewards, terminals):
        # Actor.forward scales this clipped noise by each state's legal action half-range,
        # then clips the resulting action to the same bounds used in collection.
        noise = None
        if self.target_noise and self.noise_clip:
            noise = torch.randn((*next_states.shape[:-1], ACTION_DIM), device=next_states.device, dtype=next_states.dtype)
            noise.mul_(self.target_noise).clamp_(-self.noise_clip, self.noise_clip)
        next_actions = self.target_actor(next_states, noise)
        smaller_q = torch.minimum(self.target_critic(next_states, next_actions),
                                  self.target_critic2(next_states, next_actions))
        return rewards + self.gamma * (~terminals.bool()) * smaller_q

    def _fit_critics(self, states, actions, targets, *, importance_weights=None, loss_weight=1.0):
        error1 = targets - self.critic(states, actions)
        error2 = targets - self.critic2(states, actions)
        squared = 0.5 * (error1.square() + error2.square())
        if importance_weights is not None:
            squared = squared * importance_weights.reshape_as(squared)
        loss = squared.mean()
        if loss_weight:
            self.critic_optimizer.zero_grad(set_to_none=True)
            self.critic2_optimizer.zero_grad(set_to_none=True)
            (loss_weight * loss).backward()
            self.critic_optimizer.step()
            self.critic2_optimizer.step()
        return loss.item(), torch.maximum(error1.detach().abs(), error2.detach().abs())

    def update_mc(self, states, actions, returns, *, weight=1.0):
        """Regress both online Qs on complete discounted returns without a bootstrap or policy update."""
        if not isfinite(weight) or weight < 0:
            raise ValueError("MC loss weight must be finite and nonnegative.")
        states = torch.as_tensor(states, device=self.device, dtype=torch.float32).detach()
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.float32).detach()
        returns = torch.as_tensor(returns, device=self.device, dtype=torch.float32).detach().reshape(-1)
        if (states.ndim != 2 or actions.ndim != 2 or not len(states)
                or len(states) != len(actions) or len(states) != len(returns)):
            raise ValueError("Each MC state must have one executed action and one complete return.")
        loss, _ = self._fit_critics(states, actions, returns, loss_weight=weight)
        return loss

    def update_with_td_errors(self, batch, importance_weights=None):
        """Return delayed actor loss, twin-mean critic loss, and pre-update max absolute TD error for PER."""
        states, actions, rewards, next_states, terminals = batch
        targets = self._td_targets(next_states, rewards, terminals)
        critic_loss, priorities = self._fit_critics(states, actions, targets, importance_weights=importance_weights)
        self.td_updates += 1
        if self.td_updates % self.policy_delay:
            return None, critic_loss, priorities

        self.critic.requires_grad_(False)
        try:
            actor_loss = self._actor_loss(states, importance_weights)
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)
        with torch.no_grad():
            for online, target in ((self.actor, self.target_actor), (self.critic, self.target_critic),
                                   (self.critic2, self.target_critic2)):
                for param, target_param in zip(online.parameters(), target.parameters()):
                    target_param.lerp_(param, self.tau)
        return actor_loss.item(), critic_loss, priorities
