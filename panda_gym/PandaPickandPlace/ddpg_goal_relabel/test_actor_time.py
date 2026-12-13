import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.agent import Actor, DDPG, load_actor
from goal_relabel_trial.train import ACTION_DIM, STATE_DIM


def states_at_two_times(actor):
    states = torch.zeros(2, actor.encoded_dim)
    states[:, 2], states[:, 6] = .01, .004  # Interior wrist height and half-open jaws.
    states[:, STATE_DIM:] = .2
    states[:, STATE_DIM - 1] = torch.tensor([.1, .9])
    return states


class ActorTimeTests(unittest.TestCase):
    @torch.no_grad()
    def test_ddpg_actor_and_target_mask_time_while_critics_receive_it(self):
        for geometry in ("none", "both"):
            for options, uses_time in (({}, False), ({"actor_use_time": True}, True)):
                with self.subTest(geometry=geometry, uses_time=uses_time):
                    agent = DDPG("cpu", .001, .001, .99, .01, head_geometry=geometry, **options)
                    states = states_at_two_times(agent.actor)
                    original = states.clone()
                    for actor in (agent.actor, agent.target_actor):
                        actions = actor(states)
                        self.assertEqual(torch.equal(actions[0], actions[1]), not uses_time)
                        torch.testing.assert_close(states, original, atol=0, rtol=0)

                    for critic in (agent.critic, agent.target_critic):
                        inputs = []
                        with critic.fc1.register_forward_pre_hook(
                                lambda layer, args: inputs.append(args[0].clone())):
                            critic(states, torch.zeros(2, ACTION_DIM))
                        torch.testing.assert_close(inputs[0][:, STATE_DIM - 1], original[:, STATE_DIM - 1])
                    torch.testing.assert_close(states, original, atol=0, rtol=0)

    @torch.no_grad()
    def test_policy_checkpoint_uses_saved_time_setting_and_historical_default(self):
        reference = Actor(head_geometry="both", actor_use_time=True)
        states = states_at_two_times(reference)
        baseline = reference(states)
        self.assertFalse(torch.equal(baseline[0], baseline[1]))
        masked = Actor(head_geometry="both")
        masked.load_state_dict(reference.state_dict())
        masked_actions = masked(states)
        torch.testing.assert_close(masked_actions[0], masked_actions[1], atol=0, rtol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.pt"
            for tag in (None, True, False):
                with self.subTest(actor_use_time=tag):
                    checkpoint = {"algorithm": "DDPG", "head_geometry": "both", "actor": reference.state_dict(),
                                  "output_activation": reference.output_activation}
                    if tag is not None:
                        checkpoint["actor_use_time"] = tag
                    torch.save(checkpoint, path)
                    loaded = load_actor(path)
                    expected = masked_actions if tag is False else baseline
                    torch.testing.assert_close(loaded(states), expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
