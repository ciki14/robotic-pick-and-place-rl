import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.pick_motion import has_pick_jitter


def line(distances):
    direction = np.array([2., 1., -2.]) / 3.
    return np.asarray(distances)[:, None] * direction + [.11, -.03, .17]


class PickMotionTests(unittest.TestCase):
    def test_jitter_in_initial_approach_is_not_hidden_by_later_progress(self):
        prefix = line([0., .013, 0., .013, .04, .07, .1, .14])
        self.assertTrue(has_pick_jitter(prefix))
        # A relabelled box translates the wrist path without changing its local motion.
        self.assertTrue(has_pick_jitter(prefix + [-.03, .02, 0.]))
        self.assertTrue(has_pick_jitter(line([0., .08, .16, .168, .16, .168])))

    def test_stationary_single_correction_or_smooth_detour_passes(self):
        theta = np.linspace(0., 2 * np.pi, 17)
        paths = (line([0.] * 20), line([0., .018, .035, .028, .02, .014]),
                 line([0., .001, 0., .001] * 5),
                 np.c_[.04 * np.cos(theta), .04 * np.sin(theta), np.zeros(len(theta))],
                 [[0., 0., 0.], [0., .02, 0.], [.04, .02, 0.], [.04, 0., 0.]])
        for path in paths:
            with self.subTest(path=path):
                self.assertFalse(has_pick_jitter(path))

    def test_deadband_accumulates_small_steps_and_preserves_steps_spent_waiting(self):
        mm = np.array([0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4]) * .001
        self.assertTrue(has_pick_jitter(line(mm), min_excursion=.0029))
        self.assertFalse(has_pick_jitter(line(mm), min_excursion=.005))
        paused = line([0., .01] + [.01] * 5 + [0.] * 7 + [.01])
        self.assertFalse(has_pick_jitter(paused, window_steps=12))
        self.assertTrue(has_pick_jitter(paused, window_steps=len(paused) - 1))

    def test_filter_needs_little_net_motion_after_two_reversals(self):
        path = line([0., .01, 0., .01])
        self.assertFalse(has_pick_jitter(path, max_net_ratio=.25))
        self.assertTrue(has_pick_jitter(path, max_net_ratio=.4))
        self.assertFalse(has_pick_jitter(path[:3]))

    def test_rejects_bad_parameters(self):
        for options in ({"window_steps": 2}, {"window_steps": 4.5}, {"min_excursion": 0.},
                        {"min_excursion": np.nan}, {"max_net_ratio": 1.5}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                has_pick_jitter(line([0.]), **options)


if __name__ == "__main__":
    unittest.main()
