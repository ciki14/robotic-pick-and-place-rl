import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.replay import ReplayBuffer
from ddpg_goal_relabel.test_ddpg import grasp_path
from ddpg_goal_relabel.test_replay_eviction import future_path
from goal_relabel_trial.train import ACTION_DIM, STATE_DIM


class DemoReplayTests(unittest.TestCase):
    def replay(self, *, fraction=.5, **options):
        return ReplayBuffer(6, np.random.default_rng(42), max_her_fraction=fraction, **options)

    def add_real(self, replay, rewards, demo=False, **kwargs):
        n = len(rewards)
        states = np.arange(n * STATE_DIM, dtype=np.float32).reshape(n, STATE_DIM)
        actions = np.zeros((n, ACTION_DIM), dtype=np.float32)
        return replay.add_real(states, actions, rewards, states + 1, np.zeros(n, bool), demo=demo, **kwargs)

    def rewards(self, replay):
        return sorted(replay.state_dict()["columns"][2].tolist())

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
        replay = self.replay(protect_demo=False)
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

    def test_only_confirmed_real_grasps_can_overwrite_a_full_pool_of_demos(self):
        replay = self.replay()
        self.add_real(replay, [-1., -2., -3., -4., -5., -6.], demo=True)
        before = replay.state_dict()
        self.assertEqual(self.add_real(replay, [-7., -8.], demo=[False, True]), 0)
        after = replay.state_dict()
        for key in ("active", "real_fifo", "demo_slots", "priorities", "free"):
            np.testing.assert_array_equal(before[key], after[key])
        for old, new in zip(before["columns"], after["columns"]):
            np.testing.assert_array_equal(old, new)
        self.assertEqual((replay.real_rejected_by_protection, replay.demo_rejected_by_protection), (2, 1))
        self.assertEqual(self.add_real(replay, [-9., -10.], demo=[True, False], grasp_success=True), 2)
        self.assertEqual(self.rewards(replay), [-10., -9., -6., -5., -4., -3.])
        self.assertEqual((replay.demo_size, replay.demo_evictions, replay.demo_replaced_by_real_grasp), (5, 2, 2))

    def test_only_a_whole_verified_her_path_within_quota_can_replace_demos(self):
        path = future_path()
        for fraction, admitted in ((.25, 0), (.5, 2)):
            with self.subTest(fraction=fraction):
                replay = self.replay(fraction=fraction)
                self.add_real(replay, [-1., -2., -3., -4., -5., -6.], demo=True)
                self.assertEqual(replay.add_future_place_path(path[:-1]), 0)
                self.assertEqual(replay.demo_evictions, 0)
                self.assertEqual(replay.add_future_place_path(path), admitted)
                expected = [-6., -5., -4., -3.] + ([30., 31.] if admitted else [-2., -1.])
                self.assertEqual(self.rewards(replay), expected)
                self.assertEqual(replay.demo_replaced_by_her, admitted)
                self.assertEqual((replay.demo_size, replay.her_size), (6 - admitted, admitted))
                self.assertEqual(replay.her_paths_rejected_by_cap, int(not admitted))

    def test_demo_and_her_protection_are_independent(self):
        for protect_her in (True, False):
            for protect_demo in (True, False):
                with self.subTest(protect_her=protect_her, protect_demo=protect_demo):
                    replay = self.replay(protect_her=protect_her, protect_demo=protect_demo)
                    self.add_real(replay, [-1., -2.])
                    self.assertEqual(replay.add_future_place_path(future_path()), 2)
                    self.add_real(replay, [-3., -4., -5., -6.], demo=True)
                    self.assertEqual((replay.demo_size, replay.her_size), (4, 2))
                    added = self.add_real(replay, [-7.])
                    if not protect_her:  # Older HER is evicted as a whole.
                        self.assertEqual(self.rewards(replay), [-7., -6., -5., -4., -3.])
                    elif not protect_demo:
                        self.assertEqual(self.rewards(replay), [-7., -6., -5., -4., 30., 31.])
                    else:
                        self.assertEqual(self.rewards(replay), [-6., -5., -4., -3., 30., 31.])
                    self.assertEqual(added, int(not (protect_demo and protect_her)))

    def test_resumed_fifo_and_source_tags_match_after_old_slots_are_reused(self):
        original = self.replay()
        self.add_real(original, [-1., -2., -3., -4., -5., -6.], demo=[True, False] * 3)
        self.add_real(original, [-7., -8., -9.], demo=True)
        self.assertEqual(self.rewards(original), [-9., -8., -7., -5., -3., -1.])
        self.add_real(original, [-10.], demo=True, grasp_success=True)
        snapshot = original.state_dict()
        original.update_priorities(snapshot["active"], np.arange(1, 7))
        resumed = self.replay()
        resumed.load_state_dict(original.state_dict())
        for buf in (original, resumed):
            self.assertEqual(self.add_real(buf, [-11.]), 0)
            self.assertEqual(buf.add_future_place_path(future_path()), 2)
            self.assertEqual(self.rewards(buf), [-10., -9., -8., -7., 30., 31.])
            self.assertEqual((buf.demo_evictions, buf.demo_replaced_by_real_grasp, buf.demo_replaced_by_her), (3, 1, 2))
        for key in ("real_fifo", "demo_slots", "priorities"):
            np.testing.assert_array_equal(original.state_dict()[key], resumed.state_dict()[key])
        a, b = [buf.sample_prioritized(128, .7, "cpu") for buf in (original, resumed)]
        np.testing.assert_array_equal(a[2], b[2])
        np.testing.assert_array_equal(a[3], b[3])
        self.assertEqual(a[1], b[1])
        self.assertEqual(resumed.count_demo_draws(b[2]), int((b[0][2] < 0).sum()))
        self.assertEqual(b[1], int((b[0][2] > 0).sum()))

    def test_loading_older_checkpoint_clears_demo_flags(self):
        replay = self.replay()
        self.add_real(replay, [-1., -2.], demo=True)
        state = replay.state_dict()
        state.pop("demo_slots")
        replay.load_state_dict(state)
        self.assertEqual(replay.demo_size, 0)
        _, _, slots, _ = replay.sample_prioritized(32, .4, "cpu")
        self.assertEqual(replay.count_demo_draws(slots), 0)

    def test_historical_demo_slots_remain_unprotected_when_old_run_resumes(self):
        replay = self.replay(protect_demo=False)
        self.add_real(replay, [-1., -2., -3., -4., -5., -6.], demo=[True, False] * 3)
        saved = replay.state_dict()
        # These are the fields written by the historical demo collector.
        old_fields = ("active", "columns", "priorities", "max_priority", "free", "real_fifo", "her_fifo",
                      "rng", "demo_slots", "insertion_order", "her_paths_evicted", "real_grasp_evictions",
                      "her_paths_rejected_by_cap")
        old = {key: saved[key] for key in old_fields}
        old["insertion_order"] = None  # The old protected-HER mode stored only its source FIFOs.
        restored = self.replay(protect_demo=False)
        restored.load_state_dict(old)
        self.assertEqual(restored.demo_size, 3)
        self.assertEqual(self.add_real(restored, [-7.]), 1)
        self.assertEqual(restored.demo_size, 2)
        self.assertEqual(self.rewards(restored), [-7., -6., -5., -4., -3., -2.])


if __name__ == "__main__":
    unittest.main()
