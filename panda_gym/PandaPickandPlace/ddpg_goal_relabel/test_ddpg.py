import sys
import unittest
from pathlib import Path

import numpy as np
import torch

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR))

from ddpg_goal_relabel.agent import DDPG
from ddpg_goal_relabel.replay import ReplayBuffer
from goal_relabel_trial.action_bounds import action_bounds
from goal_relabel_trial.synthetic import SyntheticTransition
from goal_relabel_trial.train import ACTION_DIM, STATE_DIM


def grasp_path(last_event):
    def frame(step, width):
        robot = np.zeros(19, dtype=np.float32)
        robot[2] = robot[9] = 0.02
        robot[6] = width
        return {"observation": robot, "object_size": np.full(3, .04, dtype=np.float32),
                "desired_goal": np.array([0., 0., .02], dtype=np.float32), "achieved_goal": robot[7:10].copy(),
                "holding": np.array([step > 0]), "episode_progress": np.array([step / 100], dtype=np.float32)}

    start, held, final = frame(0, .08), frame(1, .04), frame(2, .04)
    close = np.array([0., 0., 0., -.4], dtype=np.float32)
    return [SyntheticTransition("grasp", start, close, held, 10., True, "grasp", .04, 1, False, True),
            SyntheticTransition("place", held, close / 2, final, 20. if last_event == "place" else -20.,
                                True, last_event, .04, 2, last_event == "timeout")]


class ReplayTests(unittest.TestCase):
    def test_only_task_terminals_stop_bootstrapping_and_cutoff_samples_only_real(self):
        def replay():
            buf = ReplayBuffer(8, np.random.default_rng(42))
            state = np.zeros(STATE_DIM, dtype=np.float32)
            buf.add_real(state, np.zeros(ACTION_DIM), -7., state, True)
            for event in ("place", "timeout"):
                self.assertEqual(buf.add_hindsight([grasp_path(event)], 1.), 2)
            return buf

        buf = replay()
        batch, her_count = buf.sample(128, 1., "cpu")
        repeated, repeated_count = replay().sample(128, 1., "cpu")
        self.assertEqual(her_count, repeated_count)
        for column, duplicate in zip(batch, repeated):
            torch.testing.assert_close(column, duplicate)
        _, _, rewards, _, terminals = batch
        self.assertEqual(set(rewards.tolist()), {-7., 10., 20., -20.})
        self.assertEqual(her_count, int((rewards != -7.).sum()))
        torch.testing.assert_close(terminals, rewards != 10.)

        batch, her_count = buf.sample(128, 0., "cpu")
        self.assertEqual(her_count, 0)
        self.assertTrue((batch[2] == -7.).all() and batch[4].all())

    def test_hindsight_cannot_evict_the_last_real_failure_from_a_small_buffer(self):
        buf = ReplayBuffer(2, np.random.default_rng(3))
        state = np.zeros(STATE_DIM, dtype=np.float32)
        buf.add_real(state, np.zeros(ACTION_DIM), -4., state, True)
        buf.add_hindsight([grasp_path("place")], 1.)
        self.assertEqual((len(buf), buf.real_size, buf.her_size), (2, 1, 1))
        batch, her_count = buf.sample(8, 0., "cpu")
        self.assertEqual(her_count, 0)
        self.assertTrue((batch[2] == -4.).all())


class NetworkTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "DDPG optimizer test requires CUDA")
    def test_bounded_actions_and_independent_target_updates(self):
        torch.manual_seed(9)
        agent = DDPG("cuda:0", actor_lr=.001, critic_lr=.001, gamma=.99, tau=.1)
        states = torch.rand(12, STATE_DIM, device=agent.device) * .003
        states[::2, 6] = .008  # encoded fully open aperture
        states[1::2, 6] = 0.
        lows, highs = action_bounds(states)
        observations = states.cpu().numpy()
        np.testing.assert_array_equal(agent.act(observations), agent.act(observations))
        for sign, bound in ((-1, lows), (1, highs)):
            actions = agent.act(observations, np.full((len(states), ACTION_DIM), sign * 100.))
            np.testing.assert_allclose(actions, bound.cpu().numpy(), atol=1e-7)

        targets = (agent.target_actor, agent.target_critic)
        online = (agent.actor, agent.critic)
        old_targets = [[p.detach().clone() for p in net.parameters()] for net in targets]
        for source, target in zip(online, targets):
            for a, b in zip(source.parameters(), target.parameters()):
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
                self.assertFalse(b.requires_grad)
                torch.testing.assert_close(a, b)

        actions = agent.actor(states).detach()
        rewards = torch.linspace(-1., 1., len(states), device=agent.device)
        ended = rewards < 0
        losses = agent.update((states, actions, rewards, states.roll(1, 0), ended))
        self.assertTrue(np.isfinite(losses).all())
        for source, target, old in zip(online, targets, old_targets):
            self.assertTrue(any(not torch.equal(p, before) for p, before in zip(source.parameters(), old)))
            for a, b, before in zip(source.parameters(), target.parameters(), old):
                torch.testing.assert_close(b, torch.lerp(before, a.detach(), agent.tau))


if __name__ == "__main__":
    unittest.main()
