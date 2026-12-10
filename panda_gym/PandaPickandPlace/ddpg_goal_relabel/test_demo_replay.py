import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.replay import ReplayBuffer
from ddpg_goal_relabel.test_ddpg import grasp_path
from goal_relabel_trial.train import ACTION_DIM, STATE_DIM


class DemoReplayTests(unittest.TestCase):
    def replay(self):
        return ReplayBuffer(6, np.random.default_rng(42), max_her_fraction=.5)

    def add_real(self, replay, rewards, demo=False, **kwargs):
        n = len(rewards)
        states = np.arange(n * STATE_DIM, dtype=np.float32).reshape(n, STATE_DIM)
        actions = np.zeros((n, ACTION_DIM), dtype=np.float32)
        replay.add_real(states, actions, rewards, states + 1, np.zeros(n, bool), demo=demo, **kwargs)

    def test_mixed_real_batch_and_per_draws_survive_resume(self):
        replay = self.replay()
        self.add_real(replay, [-1., -2., -3., -4.], torch.tensor([True, False, True, False]))
        self.assertEqual(replay.add_hindsight_path(grasp_path("place")), 2)
        self.assertEqual((replay.real_size, replay.demo_size, replay.her_size), (4, 2, 2))
        _, _, slots, _ = replay.sample_prioritized(200, .4, "cpu")
        replay.update_priorities(slots, np.linspace(1., 10., len(slots)))
        restored = self.replay()
        restored.load_state_dict(replay.state_dict())
        original = replay.sample_prioritized(200, .4, "cpu")
        batch, her_draws, slots, weights = restored.sample_prioritized(200, .4, "cpu")
        np.testing.assert_array_equal(original[2], slots)
        np.testing.assert_array_equal(original[3], weights)
        rewards = batch[2].numpy()
        self.assertEqual(restored.count_demo_draws(slots), np.isin(rewards, [-1., -3.]).sum())
        self.assertEqual(her_draws, (rewards > 0).sum())
        self.assertGreater(restored.count_demo_draws(slots), restored.demo_size)
        self.assertEqual(restored.demo_size, 2)

    def test_slot_reuse_and_success_gated_her_eviction(self):
        replay = self.replay()
        self.add_real(replay, [-1., -2.], True)
        self.add_real(replay, [-3., -4., -5., -6.])
        # A new HER path displaces the two oldest real slots, both scripted.
        self.assertEqual(replay.add_hindsight_path(grasp_path("place")), 2)
        self.assertEqual((replay.demo_size, replay.her_size), (0, 2))
        self.add_real(replay, [-7.], True)
        self.assertEqual((replay.demo_size, replay.her_size), (1, 2))
        self.add_real(replay, [-8.], True, grasp_success=True)
        self.assertEqual((replay.demo_size, replay.her_size, replay.real_grasp_evictions), (2, 0, 1))
        self.add_real(replay, [-9.] * 7)
        self.assertEqual((replay.demo_size, replay.real_size, len(replay)), (0, 6, 6))

    def test_loading_older_checkpoint_clears_demo_flags(self):
        replay = self.replay()
        self.add_real(replay, [-1., -2.], demo=True)
        state = replay.state_dict()
        state.pop("demo_slots")
        replay.load_state_dict(state)
        self.assertEqual(replay.demo_size, 0)
        _, _, slots, _ = replay.sample_prioritized(32, .4, "cpu")
        self.assertEqual(replay.count_demo_draws(slots), 0)


if __name__ == "__main__":
    unittest.main()
