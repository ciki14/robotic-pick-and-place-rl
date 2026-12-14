import sys
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.pick_demo import (
    APPROACH_MIN_OPEN, legacy_open_approach_action, ready_for_handoff, scripted_approach_action, scripted_pick_action,
)
from goal_relabel_trial.action_bounds import bounds_numpy
from goal_relabel_trial.object_observation import make_env
from goal_relabel_trial.reward_rules import reward_for_step
from goal_relabel_trial.train import Scene


class PhysicalPickDemoTests(unittest.TestCase):
    def test_guidance_preserves_gripper_and_moves_even_with_closed_jaws(self):
        robot = np.zeros(19, dtype=np.float32)
        robot[:3] = [.07, .02, .15]
        cube = np.array([-.05, .02, .02], dtype=np.float32)
        obs = {"observation": robot, "achieved_goal": cube, "desired_goal": cube}
        for width, grip in ((0., 0.), (0., .3), (.07, -.3)):
            robot[6] = width
            policy = np.array([0., 0., 0., grip], dtype=np.float32)
            mixed = scripted_approach_action(obs, policy)
            self.assertLess(mixed[0], 0.)
            self.assertEqual(mixed[3], policy[3])
            np.testing.assert_array_equal(policy[:3], np.zeros(3))

    def test_handoff_uses_geometry_regardless_of_gripper_opening(self):
        robot = np.zeros(19, dtype=np.float32)
        cube = np.array([.04, -.03, .02], dtype=np.float32)
        robot[:3], robot[6] = cube, .078
        obs = {"observation": robot, "holding": [False], "achieved_goal": cube,
               "gripper_quat": [1., 0., 0., 0.], "object_size": [.04, .04, .04], "desired_goal": cube}
        self.assertTrue(ready_for_handoff(obs))
        self.assertFalse(ready_for_handoff({**obs, "holding": [True]}))
        for opening in (0., .074):
            robot[6] = opening
            self.assertTrue(ready_for_handoff(obs))
            self.assertFalse(ready_for_handoff(obs, require_open=True))
        for field, value in ((0, cube[0] + .0041), (2, cube[2] + .0091), (12, np.pi / 4)):
            with self.subTest(field=field, value=value):
                other = robot.copy()
                other[field] = value
                self.assertFalse(ready_for_handoff({**obs, "observation": other}))
        robot[6] = .08001
        self.assertEqual(legacy_open_approach_action(obs)[3], 0.)
        close = np.array([0., 0., 0., -.4], dtype=np.float32)
        self.assertEqual(scripted_approach_action(obs, close, force_open=True)[3], 0.)

    def test_legacy_open_prefix_hands_off_before_any_contact_or_closure(self):
        with closing(make_env(episode_horizon=40)) as env:
            for seed in (42, 43, 58, 146, 165, 175):
                with self.subTest(seed=seed):
                    obs = Scene(env, seed, 1).obs
                    self.assertLess(obs["observation"][6], APPROACH_MIN_OPEN)
                    simulate = env.client.stepSimulation

                    def check_substep():
                        simulate()
                        contacts = env.client.getContactPoints(bodyA=env.robot_id, bodyB=env.box_id)
                        self.assertFalse(any(point[8] <= 0. for point in contacts))

                    with patch.object(env.client, "stepSimulation", check_substep):
                        for _ in range(env.episode_horizon):
                            if ready_for_handoff(obs, require_open=True):
                                break
                            robot = obs["observation"]
                            low, high = bounds_numpy(robot[:3], robot[6])
                            action = legacy_open_approach_action(obs)
                            self.assertEqual(action.dtype, np.float32)
                            self.assertTrue(np.all(low <= action) and np.all(action <= high))
                            self.assertGreaterEqual(action[3], 0.)
                            if robot[6] < APPROACH_MIN_OPEN:
                                np.testing.assert_array_equal(action[:3], [0., 0., 0.])
                            obs, _, terminated, truncated, info = env.step(action)
                            self.assertFalse(terminated or truncated or info["collision"] or info["grasp_event"])
                        else:
                            self.fail("An open pregrasp was never reached")

                    self.assertFalse(obs["holding"][0])
                    self.assertAlmostEqual(obs["observation"][6], .078, delta=.0001)
                    # The policy can now grasp with one independent legal action.
                    robot = obs["observation"]
                    low, _ = bounds_numpy(robot[:3], robot[6])
                    policy_close = np.array([0., 0., 0., low[3]], dtype=np.float32)
                    obs, _, _, _, info = env.step(policy_close)
                    self.assertTrue(info["grasp_event"] and obs["holding"][0])
                    self.assertFalse(info["collision"])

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
