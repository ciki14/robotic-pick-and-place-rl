import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.replay import ReplayBuffer
from ddpg_goal_relabel.test_ddpg import grasp_path
from goal_relabel_trial.train import ACTION_DIM, STATE_DIM, encode


def future_path():
    template = grasp_path("place")[-1]
    frames = []
    for i, x in enumerate((0., .018, .065)):
        obs = deepcopy(template.obs)
        obs["episode_progress"][0] = (15 + i) / 100
        obs["observation"][[0, 7]] = x
        obs["achieved_goal"] = obs["observation"][7:10].copy()
        obs["desired_goal"][0] = .08
        frames.append(obs)
    return [replace(template, obs=before, next_obs=after, action=np.array([.36, 0., 0., -.123456], np.float32),
                    event="place" if i else "move", terminated=bool(i), reward=30. + i,
                    starts_trajectory=i == 0, episode_step=16 + i)
            for i, (before, after) in enumerate(zip(frames, frames[1:]))]


class ReplayEvictionTests(unittest.TestCase):
    def replay(self, *, protect=False, fraction=.5):
        return ReplayBuffer(6, np.random.default_rng(99), protect_her=protect, max_her_fraction=fraction)

    def add_real(self, buf, reward, *, grasp=False):
        state = np.zeros(STATE_DIM, dtype=np.float32)
        buf.add_real(state, np.zeros(ACTION_DIM), reward, state, False, grasp_success=grasp)

    def check_rewards(self, buf, expected):
        uniform, uniform_her = buf.sample(512, "cpu")
        prioritized, per_her, _, weights = buf.sample_prioritized(512, .6, "cpu")
        for batch, drawn_her in ((uniform, uniform_her), (prioritized, per_her)):
            self.assertEqual(set(batch[2].tolist()), set(expected))
            self.assertEqual(drawn_her, int((batch[2] > 0).sum()))
        self.assertTrue(weights.isfinite().all() and (weights > 0).all())

    def test_fifo_compares_age_across_sources_including_after_resume(self):
        buf = self.replay()
        self.add_real(buf, -1.)
        self.add_real(buf, -2.)
        buf.add_hindsight_path(grasp_path("place"))
        self.add_real(buf, -3.)
        self.add_real(buf, -4.)
        self.add_real(buf, -5., grasp=True)  # Oldest real entry still precedes HER.
        self.check_rewards(buf, {-2., -3., -4., -5., 10., 20.})
        _, _, slots, _ = buf.sample_prioritized(6, .6, "cpu")
        buf.update_priorities(slots, np.arange(6.))
        resumed = self.replay()
        resumed.load_state_dict(buf.state_dict())
        for replay in (buf, resumed):
            self.add_real(replay, -6.)
            self.add_real(replay, -7.)  # Failed grasp evicts both rows of the oldest path.
            self.assertEqual((len(replay), replay.her_paths_evicted, replay.real_grasp_evictions), (5, 1, 0))
            self.check_rewards(replay, {-3., -4., -5., -6., -7.})
        original, restored = (b.sample_prioritized(50, .6, "cpu") for b in (buf, resumed))
        np.testing.assert_array_equal(original[2], restored[2])
        np.testing.assert_array_equal(original[3], restored[3])

    def test_cap_displaces_oldest_her_even_with_protection_disabled(self):
        buf = self.replay(fraction=.34)
        for i in range(1, 5):
            self.add_real(buf, -float(i))
        self.assertEqual(buf.add_hindsight_path(grasp_path("place")), 2)
        self.assertEqual(buf.add_future_place_path(future_path()), 2)
        self.assertEqual(buf.her_paths_evicted, 1)
        self.check_rewards(buf, {-1., -2., -3., -4., 30., 31.})

    def test_protected_legacy_checkpoint_keeps_her_until_real_grasp(self):
        buf = self.replay(protect=True)
        for i in range(4):
            self.add_real(buf, -1.)
        buf.add_future_place_path(future_path())
        old = buf.state_dict()
        old.pop("insertion_order")
        resumed = self.replay(protect=True)
        resumed.load_state_dict(old)
        for _ in range(8):
            self.add_real(resumed, -2.)
        self.check_rewards(resumed, {-2., 30., 31.})
        self.add_real(resumed, -3., grasp=True)
        self.assertEqual(resumed.real_grasp_evictions, 1)
        self.check_rewards(resumed, {-2., -3.})

    def test_place_future_encodes_actual_held_frames_commands_and_first_terminal(self):
        buf = ReplayBuffer(6, np.random.default_rng(8), head_geometry="both", max_her_fraction=.5)
        state = np.zeros(STATE_DIM + 12)
        for _ in range(3):
            buf.add_real(state, np.zeros(ACTION_DIM), -1., state, False)
        path = future_path()
        self.assertEqual(buf.add_hindsight_path(path), 0)
        self.assertEqual(buf.add_future_place_path(path), 2)
        batch, _ = buf.sample(512, "cpu")
        for item in path:
            i = np.flatnonzero(batch[2].numpy() == item.reward)[0]
            np.testing.assert_array_equal(batch[0][i], encode(item.obs, head_geometry="both"))
            np.testing.assert_array_equal(batch[1][i], item.action)
            np.testing.assert_array_equal(batch[3][i], encode(item.next_obs, head_geometry="both"))
            self.assertEqual(batch[4][i].item(), item.terminated)

    def test_invalid_place_paths_do_not_displace_existing_data(self):
        buf = self.replay()
        for _ in range(4):
            self.add_real(buf, -1.)
        self.assertEqual(buf.add_hindsight_path(grasp_path("place")), 2)
        start, end = future_path()
        for path in ([start], [replace(start, event="grasp"), end],
                     [replace(start, obs={**start.obs, "holding": [0]}), end],
                     [replace(start, obs={**start.obs, "achieved_goal": start.obs["desired_goal"]}), end],
                     [start, replace(end, next_obs={**end.next_obs, "achieved_goal": start.obs["achieved_goal"]})],
                     [start, replace(end, obs={**end.obs, "episode_progress": np.array([.99])})],
                     [start, replace(end, episode_step=25)], [start, replace(end, starts_trajectory=True)],
                     [start, replace(end, reward=float("nan"))], [start, replace(end, action=np.ones(4))]):
            self.assertEqual(buf.add_future_place_path(path), 0)
        self.assertEqual(buf.her_paths_evicted, 0)
        self.check_rewards(buf, {-1., 10., 20.})


if __name__ == "__main__":
    unittest.main()
