import sys
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.pick_demo import scripted_pick_action
from goal_relabel_trial.action_bounds import bounds_numpy
from goal_relabel_trial.object_observation import make_env
from goal_relabel_trial.reward_rules import reward_for_step


class PhysicalPickDemoTests(unittest.TestCase):
    def test_partial_closure_never_requests_transport_toward_goal(self):
        # A partial aperture can occur before the opposing pad bears load.
        pose = np.zeros(19, dtype=np.float32)
        pose[:3] = [.07, .02, .024]
        pose[6] = .045
        cube = np.array([.07, .02, .02], dtype=np.float32)
        obs = {"observation": pose, "achieved_goal": cube,
               "desired_goal": np.array([-.10, .12, .18], dtype=np.float32)}
        action = scripted_pick_action(obs)
        other = scripted_pick_action({**obs, "desired_goal": -obs["desired_goal"]})
        np.testing.assert_array_equal(action, other)
        self.assertEqual(action.dtype, np.float32)
        np.testing.assert_array_equal(action[:2], [0., 0.])
        self.assertLessEqual(action[2], 0.)
        self.assertEqual(action[3], bounds_numpy(pose[:3], pose[6])[0][3])

    def test_open_approaches_end_in_confirmed_physical_grasps_from_different_resets(self):
        with closing(make_env(episode_horizon=40)) as env:
            for seed in (0, 3, 5, 23, 30, 42, 48, 94):
                with self.subTest(seed=seed):
                    obs, _ = env.reset(seed=seed)
                    commanded_open = False
                    for _ in range(env.episode_horizon):
                        self.assertFalse(obs["holding"][0])
                        action = scripted_pick_action(obs)
                        robot = obs["observation"]
                        low, high = bounds_numpy(robot[:3], robot[6])
                        self.assertTrue(np.all(low <= action) and np.all(action <= high))
                        if np.linalg.norm(robot[:2] - obs["achieved_goal"][:2]) > .004:
                            self.assertEqual(action[3], high[3])
                            commanded_open = True
                        obs, reward, terminated, truncated, info = env.step(action)
                        self.assertFalse(info["collision"] or truncated)
                        if info["grasp_event"]:
                            self.assertTrue(obs["holding"][0])
                            self.assertLess(action[3], 0.)
                            self.assertAlmostEqual(reward, reward_for_step(action, info["step_duration"],
                                                   grasp=True, placed=info["place_event"]))
                            break
                        self.assertFalse(terminated)
                    else:
                        self.fail("No physically confirmed grasp during the pick demonstration")
                    self.assertTrue(commanded_open)
