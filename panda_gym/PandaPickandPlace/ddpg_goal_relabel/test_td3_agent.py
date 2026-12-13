import sys
import unittest
from copy import deepcopy
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddpg_goal_relabel.td3_agent import TD3
from goal_relabel_trial.action_bounds import action_bounds
from goal_relabel_trial.train import ACTION_DIM, STATE_DIM


def new_agent(**kwargs):
    return TD3("cpu", actor_lr=0.001, critic_lr=0.001, gamma=0.9, tau=0.25, **kwargs)


def make_batch(count=8):
    states = torch.randn(count, STATE_DIM) * 0.001
    states[:, 2] = 0.01  # Encoded z = 10 cm.
    states[:, 6] = 0.004
    actions = torch.zeros(count, ACTION_DIM)
    rewards = torch.linspace(-1, 2, count)
    return states, actions, rewards, states.clone(), torch.zeros(count, dtype=torch.bool)


def set_constant_q(critic, value):
    with torch.no_grad():
        critic.fc4.weight.zero_()
        critic.fc4.bias.fill_(value)


class TD3AgentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)

    def test_clipped_double_target_terminal_mask_per_weights_and_max_priority(self):
        agent = new_agent()
        self.assertFalse(torch.equal(agent.critic.fc1.weight, agent.critic2.fc1.weight))
        set_constant_q(agent.critic, 3.0)
        set_constant_q(agent.critic2, -1.0)
        set_constant_q(agent.target_critic, 5.0)
        set_constant_q(agent.target_critic2, -2.0)
        states, actions, _, next_states, _ = make_batch(2)
        batch = states, actions, torch.tensor([1., 4.]), next_states, torch.tensor([False, True])
        weights = torch.tensor([1., .25])
        actor_loss, loss, priority = agent.update_with_td_errors(batch, weights)
        self.assertIsNone(actor_loss)
        # Bootstrap once on the smaller target Q. The terminal return is exactly 4.
        targets = torch.tensor([1. + .9 * -2., 4.])
        expected_loss = (weights * ((targets - 3.).square() + (targets + 1.).square()) / 2).mean()
        self.assertAlmostEqual(loss, expected_loss.item(), places=6)
        torch.testing.assert_close(priority, torch.tensor([3.8, 5.]))

    def test_smoothing_uses_legal_half_range_and_shared_target_command(self):
        agent = new_agent(target_noise=10., noise_clip=.12)
        states, _, rewards, next_states, terminals = make_batch(12)
        next_states[:, 0] = .016  # The wrist is at the workspace's upper x limit.
        next_states[:, 6] = .008  # Fully open jaws.
        captured = []
        def capture_inputs(module, inputs):
            captured.append(inputs[1].detach().clone())
        with agent.target_critic.register_forward_pre_hook(capture_inputs), agent.target_critic2.register_forward_pre_hook(capture_inputs):
            agent._td_targets(next_states, rewards, terminals)
        q1_actions, q2_actions = captured
        torch.testing.assert_close(q1_actions, q2_actions)
        baseline = agent.target_actor(next_states)
        low, high = action_bounds(next_states)
        self.assertTrue(((q1_actions >= low) & (q1_actions <= high)).all())
        offset = (q1_actions - baseline).abs()
        self.assertTrue((offset <= .12 * (high - low) / 2 + 1e-6).all())
        self.assertGreater(offset.max().item(), .1)

    def test_logit_penalty_reaches_saturated_gripper_only_on_delayed_actor_update(self):
        agent = new_agent(actor_logit_l2=.002)
        with torch.no_grad():
            agent.actor.fc4.weight.zero_()
            agent.actor.fc4.bias.fill_(0.)
            agent.actor.fc4.bias[3] = -700.
        batch = make_batch()
        self.assertIsNone(agent.update_with_td_errors(batch)[0])
        self.assertIsNone(agent.actor.fc4.bias.grad)
        loss = agent.update_with_td_errors(batch)[0]
        self.assertGreater(loss, 900.)
        self.assertAlmostEqual(agent.actor.fc4.bias.grad[3].item(), -2.8, places=4)

    def test_delayed_actor_and_all_targets_resume_at_same_td_update(self):
        agent = new_agent()
        start = deepcopy(agent.state_dict())
        batch = make_batch()
        self.assertIsNone(agent.update_with_td_errors(batch)[0])
        for name in ("actor", "target_actor", "target_critic", "target_critic2"):
            torch.testing.assert_close(getattr(agent, name).state_dict(), start[name], rtol=0, atol=0)

        restored = new_agent()
        restored.load_state_dict(deepcopy(agent.state_dict()))
        self.assertEqual(restored.td_updates, 1)
        noise_rng = torch.get_rng_state()
        actor_loss, critic_loss, priorities = agent.update_with_td_errors(batch)
        torch.set_rng_state(noise_rng)
        restored_actor, restored_critic, restored_priorities = restored.update_with_td_errors(batch)
        self.assertIsInstance(actor_loss, float)
        self.assertEqual((actor_loss, critic_loss), (restored_actor, restored_critic))
        torch.testing.assert_close(priorities, restored_priorities, rtol=0, atol=0)
        torch.testing.assert_close(agent.state_dict(), restored.state_dict(), rtol=0, atol=0)
        for online, target in (("actor", "target_actor"), ("critic", "target_critic"), ("critic2", "target_critic2")):
            target_weights = getattr(agent, target).state_dict()
            online_weights = getattr(agent, online).state_dict()
            self.assertTrue(any(not torch.equal(p, start[target][k]) for k, p in target_weights.items()))
            for k, p in target_weights.items():
                torch.testing.assert_close(p, start[target][k].lerp(online_weights[k], agent.tau))

    def test_mc_fits_both_critics_without_advancing_policy_or_targets(self):
        agent = new_agent()
        set_constant_q(agent.critic, -3.)
        set_constant_q(agent.critic2, 1.)
        states, actions, _, _, _ = make_batch()
        returns = torch.full((len(states),), 2.)
        start = deepcopy(agent.state_dict())
        self.assertEqual(agent.update_mc(states, actions, returns, weight=0), 13.)
        torch.testing.assert_close(start, agent.state_dict(), rtol=0, atol=0)
        loss = agent.update_mc(states.numpy(), actions.numpy(), returns.numpy(), weight=.5)
        self.assertEqual(loss, 13.)
        q1, q2 = agent.predict_q(states.numpy(), actions.numpy())
        self.assertTrue((q1 > -3).all() and (q2 > 1).all())
        self.assertFalse(q1.requires_grad or q2.requires_grad)
        for name in ("actor", "target_actor", "target_critic", "target_critic2", "actor_optimizer", "td_updates"):
            torch.testing.assert_close(start[name], agent.state_dict()[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
