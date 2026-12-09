import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from reward_rules import (RewardWeights, classify_contact, grasp_alignment, inner_pad_links,
                          reward_costs, reward_for_step)


class SharedRewardTests(unittest.TestCase):
    def test_command_magnitude_and_elapsed_seconds_are_separate(self):
        a = np.array([1., 0., 0., -1.])
        np.testing.assert_allclose(reward_costs(a, .04), [.02, .004, .01])
        np.testing.assert_allclose(reward_costs(a / 2, .04), [.005, .002, .01])
        self.assertAlmostEqual(reward_for_step(a / 2, .04), -.017)
        self.assertEqual(reward_costs(a / 2, .04), reward_costs(-a / 2, .04))
        self.assertAlmostEqual(reward_for_step(a / 2, .04, weights=RewardWeights(drop=None)), -.016)
        self.assertAlmostEqual(reward_for_step(a, .08), 2 * reward_for_step(a, .04))
        self.assertAlmostEqual(reward_for_step(np.zeros(4), .04), -.01)
        self.assertEqual(reward_for_step(a, 0, collision=True), 0.)
        with self.assertRaises(ValueError):
            RewardWeights(time=-1)
        with self.assertRaises(ValueError):
            RewardWeights(drop=10)
        with self.assertRaises(ValueError):
            RewardWeights(place=10)

    def test_event_priority_and_dense_term(self):
        a = [0, 0, 0, -1]
        self.assertAlmostEqual(reward_for_step(a, .04, grasp=True), 9.986)
        self.assertAlmostEqual(reward_for_step(a, .04, collision=True, grasp=True, placed=True), -.014)
        self.assertAlmostEqual(reward_for_step(a, .04, collision=True, distance=.2),
                               reward_for_step(a, .04, distance=.2))
        self.assertAlmostEqual(reward_for_step(a, .04, collision=True, weights=RewardWeights(collision=.25)), -.264)
        self.assertAlmostEqual(reward_for_step(a, .04, placed=True, distance=.2), 19.978)
        self.assertAlmostEqual(reward_for_step(a, .04, dropped=True), -15.014)
        self.assertAlmostEqual(reward_for_step(a, .04, dropped=True, collision=True, timeout=True), -35.014)

    def test_deadline_and_simultaneous_events(self):
        a = [0, 0, 0, -1]
        self.assertAlmostEqual(reward_for_step(a, .04, timeout=True), -20.014)
        self.assertAlmostEqual(reward_for_step(a, .04, timeout=True, grasp=True), -10.014)
        self.assertAlmostEqual(reward_for_step(a, .04, timeout=True, placed=True), 19.986)
        self.assertAlmostEqual(reward_for_step(a, .04, timeout=True, collision=True), -20.014)
        self.assertAlmostEqual(reward_for_step(a, .04, timeout=True, distance=.5,
                                               weights=RewardWeights(timeout=4)), -4.034)

    def test_contact_normal_orientation_and_external_collision(self):
        wrist = Rotation.from_euler("xyz", [180, 0, 42], degrees=True)
        jaw = wrist.apply([0, 1, 0])
        def point(link, normal):
            return (0, 0, 1, link, -1, None, None, normal, -.0001, 1.)
        pads = inner_pad_links([point(9, jaw), point(10, -jaw)], wrist)
        kw = dict(pad_links=pads, closing=True, holding=False, aligned=True, width_matches=True)
        self.assertEqual(classify_contact({9}, loaded_links={9}, **kw), "closing")
        self.assertEqual(classify_contact({9, 10}, loaded_links={9, 10}, **kw), "grasp")
        self.assertEqual(classify_contact({9, 10}, loaded_links={9, 10},
                                         **dict(kw, aligned=False, holding=True)), "held")
        self.assertEqual(classify_contact({9}, loaded_links={9},
                                         **dict(kw, aligned=False, holding=True)), "collision")
        self.assertEqual(classify_contact({8, 9, 10}, loaded_links={9, 10}, **kw), "collision")
        pads = inner_pad_links([point(9, jaw), point(9, -jaw), point(10, -jaw)], wrist)
        self.assertEqual(classify_contact({9, 10}, **dict(kw, pad_links=pads, holding=True)), "collision")

    def test_box_width_projects_in_measured_frame(self):
        box = Rotation.from_euler("z", 90, degrees=True)
        wrist = Rotation.from_euler("x", 180, degrees=True)
        size = [.06, .03, .04]
        self.assertEqual(grasp_alignment([0,0,0], wrist, .06, [0,0,0], box, size), (True, True))
        self.assertEqual(grasp_alignment([0,0,0], wrist, .03, [0,0,0], box, size), (True, False))
        self.assertFalse(grasp_alignment([0,0,0], wrist, .06, [0,.02,0], box, size)[0])


if __name__ == "__main__":
    unittest.main()
