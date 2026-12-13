import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddpg_goal_relabel.agent import Actor, DDPG, load_actor
from ddpg_goal_relabel.td3_agent import TD3
from goal_relabel_trial.action_bounds import action_bounds
from goal_relabel_trial.train import STATE_DIM


class OutputActivationTests(unittest.TestCase):
    def test_softsign_mapping_and_gradient_at_large_logits(self):
        state = torch.zeros(STATE_DIM)
        state[2], state[6] = .01, .004  # Interior xyz and symmetric jaw travel.
        logits = torch.tensor([-12., -2., 2., 12.])
        low, high = action_bounds(state)
        for activation in ("softsign", "tanh"):
            with self.subTest(activation=activation):
                actor = Actor(output_activation=activation)
                with torch.no_grad():
                    actor.fc4.weight.zero_()
                    actor.fc4.bias.copy_(logits)
                normalized = actor(state) / ((high - low) / 2)
                if activation == "softsign":
                    expected = logits / (1 + logits.abs())
                    derivative = 1 / (1 + logits.abs()).square()
                else:
                    expected = logits.tanh()
                    derivative = 1 - expected.square()
                torch.testing.assert_close(normalized, expected)
                normalized.sum().backward()
                torch.testing.assert_close(actor.fc4.bias.grad, derivative)

    def test_noise_and_state_dependent_limits_apply_to_both_activations(self):
        states = torch.zeros(2, STATE_DIM)
        states[:, :3] = torch.tensor([[-.020, -.018, .001], [.016, .018, .027]])
        states[:, 6] = torch.tensor([0., .008])
        low, high = action_bounds(states)
        noise = torch.tensor([[.2, -.3, .4, -.1], [-.3, .4, -.5, .2]])
        for activation in ("tanh", "softsign"):
            actor = Actor(output_activation=activation)
            expected = (actor(states) + (high - low) * noise / 2).clamp(low, high)
            torch.testing.assert_close(actor(states, noise), expected)
            torch.testing.assert_close(actor(states, torch.full_like(noise, -10.)), low)
            torch.testing.assert_close(actor(states, torch.full_like(noise, 10.)), high)

    def test_defaults_targets_and_portable_checkpoint_compatibility(self):
        params = dict(actor_lr=.001, critic_lr=.001, gamma=.99, tau=.01)
        self.assertEqual(Actor().output_activation, "softsign")
        for agent, activation in ((DDPG("cpu", **params), "softsign"), (TD3("cpu", **params), "softsign"),
                                  (TD3("cpu", output_activation="tanh", **params), "tanh")):
            self.assertEqual(agent.actor.output_activation, activation)
            self.assertEqual(agent.target_actor.output_activation, activation)
        with self.assertRaisesRegex(ValueError, "activation"):
            Actor(output_activation="unknown")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.pt"
            for algorithm, tag in (("DDPG", None), ("TD3", None), ("TD3", "tanh"), ("TD3", "softsign")):
                activation = tag or "tanh"
                with self.subTest(algorithm=algorithm, tag=tag):
                    actor = Actor(head_geometry="both", output_activation=activation)
                    state = torch.zeros(actor.encoded_dim)
                    state[2], state[6] = .01, .004
                    with torch.no_grad():
                        actor.fc4.bias.fill_(3.)
                    payload = {"actor": actor.state_dict(), "algorithm": algorithm, "head_geometry": "both"}
                    if tag is not None:
                        payload["output_activation"] = tag
                    torch.save(payload, path)
                    loaded = load_actor(path)
                    self.assertEqual(loaded.output_activation, activation)
                    torch.testing.assert_close(loaded(state), actor(state), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
