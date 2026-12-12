import sys
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from optimized.teacher import Teacher

if __package__:
    from .contact_environment import ContactTask
    from .grasp_clearance import loaded_finger_positions
    from .object_observation import make_env
    from .reward_rules import RewardWeights, reward_for_step
else:
    from contact_environment import ContactTask
    from grasp_clearance import loaded_finger_positions
    from object_observation import make_env
    from reward_rules import RewardWeights, reward_for_step


class ContactTaskTests(unittest.TestCase):
    def test_recorded_carry_substeps_match_physical_transitions_and_action_clock(self):
        with closing(make_env()) as base, closing(make_env()) as tracked:
            obs, _ = base.reset(seed=42)
            tracked.reset(seed=42)
            tracked.record_carry_substeps = True
            teacher = Teacher()
            eligible_samples = 0
            for _ in range(base.episode_horizon):
                holding = bool(obs["holding"][0])
                action = teacher.act(obs)
                obs, *out, info = base.step(action)
                actual, *tracked_out, trace = tracked.step(action)
                self.assertEqual(out, tracked_out)
                for key in obs:
                    np.testing.assert_array_equal(actual[key], obs[key])
                self.assertFalse(info["carry_substeps"])
                samples = trace["carry_substeps"]
                self.assertEqual(bool(samples), holding)
                if samples:
                    np.testing.assert_allclose([s[0] for s in samples],
                                               tracked.substep_dt * np.arange(1, len(samples) + 1))
                    self.assertEqual(samples[-1][0], info["step_duration"])
                    for key in actual:
                        np.testing.assert_array_equal(samples[-1][1][key], actual[key])
                    self.assertTrue(all(s[1]["episode_progress"][0] == actual["episode_progress"][0] for s in samples))
                    eligible_samples += sum(s[2] for s in samples)
                if out[1] or out[2]:
                    break
            self.assertTrue(trace["place_event"])
            self.assertGreater(eligible_samples, 0)

    def test_native_holding_observation_preserves_physics_reward_and_episode_end(self):
        for scenario in ("grasp_then_drop", "palm_contact", "native_goal"):
            with self.subTest(scenario=scenario), closing(make_env(native=True)) as native, \
                    closing(make_env(native=True, observe_holding=True)) as sensed:
                plain, plain_info = native.reset(seed=42)
                obs, info = sensed.reset(seed=42)
                self.assertEqual(info, plain_info)
                self.assertEqual(obs["holding"].tolist(), [0])
                self.assertTrue(sensed.observation_space.contains(obs))
                if scenario == "palm_contact":
                    for env in (native, sensed):
                        sim = env.unwrapped.sim
                        palm = sim.physics_client.getLinkState(sim._bodies_idx[env.unwrapped.robot.body_name], 8)[0]
                        sim.set_base_pose("object", np.array(palm) + [0.048, 0, 0], np.array([0, 0, 0, 1]))
                elif scenario == "native_goal":
                    for env in (native, sensed):
                        env.unwrapped.task.goal = plain["achieved_goal"].copy()
                teacher = Teacher()
                grasped = dropped = False
                with patch.object(sensed, "_inspect", wraps=sensed._inspect) as inspect_contact:
                    for step in range(1, native.episode_horizon + 1):
                        if scenario == "grasp_then_drop":
                            action = [0, 0, 0, 1] if grasped else teacher.act(plain)
                        else:
                            action = [0, 0, 0, -0.5]
                        action = np.asarray(action, dtype=np.float32)
                        plain, *native_out = native.step(action)
                        obs, *observed_out = sensed.step(action)
                        self.assertEqual(native_out, observed_out)
                        self.assertEqual(inspect_contact.call_count, step * sensed.sim.n_substeps)
                        for key, value in plain.items():
                            np.testing.assert_array_equal(obs[key], value)
                        holding = bool(obs["holding"][0])
                        dropped |= grasped and not holding
                        grasped |= holding
                        if native_out[1] or native_out[2]:
                            break
                if scenario == "grasp_then_drop":
                    self.assertTrue(grasped and dropped)
                    self.assertTrue(native_out[2])
                elif scenario == "native_goal":
                    self.assertTrue(native_out[1])

    def test_idle_task_hits_deadline_once_but_native_env_only_truncates(self):
        action = np.zeros(4, dtype=np.float32)
        with closing(make_env()) as env:
            _, reset_info = env.reset(seed=42)
            self.assertFalse(reset_info["timeout"])
            self.assertEqual(env.episode_horizon, 100)
            for step in range(1, 101):
                obs, reward, terminated, truncated, info = env.step(action)
                self.assertAlmostEqual(obs["episode_progress"][0], step / 100)
                self.assertEqual(terminated, step == 100)
                self.assertEqual(info["timeout"], step == 100)
                self.assertFalse(truncated or info["collision"] or info["is_success"])
                self.assertAlmostEqual(reward, -0.01 - (20 if step == 100 else 0))
            with self.assertRaises(gym.error.ResetNeeded):
                env.step(action)
            obs, _ = env.reset(seed=42)
            self.assertEqual(obs["episode_progress"][0], 0)
            self.assertFalse(env.step(action)[-1]["timeout"])
        with closing(make_env(native=True)) as env:
            env.reset(seed=42)
            for step in range(1, 101):
                obs, reward, terminated, truncated, info = env.step(action)
                self.assertAlmostEqual(obs["episode_progress"][0], step / 100)
                self.assertEqual(truncated, step == 100)
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertEqual(reward, -1.0)
            self.assertNotIn("timeout", info)

    def test_external_cutoff_does_not_consume_task_timeout_penalty(self):
        limited = gym.wrappers.TimeLimit(make_env(native=True), max_episode_steps=2)
        with closing(ContactTask(limited)) as env:
            env.reset(seed=42)
            self.assertEqual(env.episode_horizon, 100)
            action = np.zeros(4, dtype=np.float32)
            self.assertFalse(env.step(action)[2])
            obs, reward, terminated, truncated, info = env.step(action)
            self.assertAlmostEqual(obs["episode_progress"][0], 2 / 100)
            self.assertTrue(truncated)
            self.assertFalse(terminated or info["timeout"])
            self.assertAlmostEqual(reward, -0.01)

    def test_explicit_horizon_sets_both_task_clock_and_underlying_time_limit(self):
        for native in (False, True):
            with self.subTest(native=native), closing(make_env(native=native, episode_horizon=3)) as env:
                env.reset(seed=42)
                self.assertEqual(env.spec.max_episode_steps, 3)
                for step in (1, 2, 3):
                    obs, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
                    self.assertAlmostEqual(obs["episode_progress"][0], step / 3)
                    self.assertEqual(terminated, step == 3 and not native)
                    self.assertEqual(truncated, step == 3 and native)

    def test_palm_collision_charges_pick_once_and_preserves_deadline(self):
        for horizon in (1, 7):
            with self.subTest(horizon=horizon), closing(ContactTask(make_env(native=True), episode_horizon=horizon)) as env:
                env.reset(seed=42)
                palm = env.client.getLinkState(env.robot_id, 8)[0]
                env.sim.set_base_pose("object", np.array(palm) + [0.048, 0, 0], np.array([0, 0, 0, 1]))
                action = np.array([0, 0, 0, -0.5], dtype=np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                self.assertAlmostEqual(obs["episode_progress"][0], 1 / horizon)
                self.assertTrue(info["collision"])
                self.assertTrue(info["pick_collision"])
                self.assertEqual(info["pick_collision_cost"], 5.)
                self.assertFalse(truncated or info["is_success"] or info["grasp_event"])
                self.assertEqual(terminated, horizon == 1)
                self.assertEqual(info["timeout"], horizon == 1)
                self.assertEqual(info["step_duration"], env.sim.dt)
                self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt, timeout=horizon == 1) - 5.)
                if terminated:
                    with self.assertRaises(gym.error.ResetNeeded):
                        env.step(action)
                else:
                    env.step(action)

    def test_collision_vetoes_new_grasp_on_same_action_and_allows_clean_recovery(self):
        action = np.array([0, 0, 0, -0.5], dtype=np.float32)
        for events in (("grasp", "collision"), ("collision", "grasp"), ("collision", "grasp", "collision")):
            with self.subTest(events=events), closing(make_env()) as env:
                env.reset(seed=42)
                sequence = iter(events)

                def sense(closing):
                    event = next(sequence, "held")
                    if event == "grasp":
                        env.holding = True
                    return event, env.holding

                with patch.object(env, "_inspect", side_effect=sense) as inspect_contact:
                    obs, reward, terminated, _, info = env.step(action)
                    self.assertTrue(info["collision"])
                    self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt) - 5.)
                    self.assertFalse(terminated or info["grasp_event"] or info["place_event"] or obs["holding"][0])
                    self.assertEqual(inspect_contact.call_count, env.sim.n_substeps)
                    sequence = iter(("grasp",))
                    obs, reward, _, _, info = env.step(action)
                    self.assertFalse(info["collision"])
                    self.assertEqual(info["pick_collision_cost"], 0.)
                    self.assertTrue(info["grasp_event"] and obs["holding"][0])
                    self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt, grasp=True))

    def test_continuous_grip_at_goal_requires_clean_action_to_place(self):
        with closing(make_env()) as env:
            env.reset(seed=42)
            env.holding = env.grasp_awarded = True
            action = np.zeros(4, dtype=np.float32)
            contacts = [("collision", True)] + [("held", True)] * env.sim.n_substeps
            with patch.object(env, "_inspect", side_effect=contacts), patch.object(env.unwrapped.task, "is_success", return_value=True):
                obs, reward, terminated, _, info = env.step(action)
                self.assertTrue(info["collision"] and obs["holding"][0])
                self.assertEqual(info["pick_collision_cost"], 0.)
                self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt))
                self.assertFalse(terminated or info["place_event"] or info["grasp_event"])
                _, reward, terminated, _, info = env.step(action)
                self.assertTrue(terminated and info["place_event"])
                self.assertFalse(info["collision"] or info["grasp_event"])
                self.assertAlmostEqual(reward, reward_for_step(action, env.substep_dt, placed=True))

    def test_empty_close_and_native_goal_cannot_earn_event_rewards(self):
        with closing(make_env()) as env:
            obs, _ = env.reset(seed=42)
            env.unwrapped.task.goal = obs["achieved_goal"].copy()
            action = np.array([0, 0, 0, -1.0], dtype=np.float32)
            _, reward, terminated, _, info = env.step(action)
            self.assertFalse(terminated or info["grasp_event"] or info["is_success"])
            self.assertTrue(info["native_success"])
            self.assertFalse(info["drop_event"])
            self.assertEqual(info["step_duration"], env.sim.dt)
            self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt))

    def test_table_and_airborne_releases_under_current_and_historical_rewards(self):
        # A supported release, a second physical pinch, then a release in mid-air.
        for mode, weight, table_drops, total_grasps, total_drops in (
                ("gripper_actions", 15., 1, 2, 2), ("off_target_release", 15., 1, 2, 2),
                ("fall", 15., 0, 2, 1), ("fall", None, 0, 1, 0)):
            weights = RewardWeights(drop=weight)
            with self.subTest(mode=mode, weight=weight), closing(make_env(weights=weights, release_penalty_mode=mode)) as env:
                obs, _ = env.reset(seed=42)
                env.unwrapped.task.goal = np.array([-.13, -.13, .19])
                teacher = Teacher()
                grasps, drops = [], []

                def step(action):
                    nonlocal obs
                    held_before = bool(obs["holding"][0])
                    action = np.asarray(action, dtype=np.float32)
                    obs, reward, terminated, truncated, info = env.step(action)
                    self.assertFalse(terminated or truncated)
                    if info["grasp_event"]:
                        grasps.append(reward)
                    if info["drop_event"]:
                        drops.append(reward)
                    if mode == "off_target_release":
                        self.assertEqual(info["drop_event_count"], int(held_before and not obs["holding"][0]))
                    self.assertAlmostEqual(reward, reward_for_step(action, info["step_duration"],
                                           collision=info["collision"], pick_collision=info["pick_collision"],
                                           grasp=info["grasp_event"],
                                           dropped=info["drop_event_count"], weights=weights))

                def acquire():
                    for _ in range(25):
                        step(teacher.act(obs))
                        if obs["holding"][0]:
                            return
                    self.fail("Failed to establish physical pinch")

                acquire()
                for _ in range(6):
                    step([0., 0., 0., -1.])
                for _ in range(14):
                    step([0., 0., 0., 1.])
                self.assertFalse(obs["holding"][0])
                self.assertEqual((len(grasps), len(drops)), (1, table_drops))
                acquire()
                for _ in range(6):
                    step([0., 0., .5, -1.])
                self.assertTrue(obs["holding"][0])
                self.assertGreater(obs["achieved_goal"][2], .08)
                for _ in range(14):
                    step([0., 0., 0., 1.])
                self.assertFalse(obs["holding"][0])
                self.assertEqual((len(grasps), len(drops)), (total_grasps, total_drops))
                if drops:
                    self.assertLess(grasps[-1] + drops[0], 0.)

    def test_release_uses_goal_tolerance_at_loss_in_three_dimensions(self):
        # A slip on the first substep can reach the goal before a legal held placement.
        with closing(make_env(release_penalty_mode="off_target_release")) as env:
            task = env.unwrapped.task
            radius = task.distance_threshold
            for distance, cost in ((radius - .001, 0.), (radius, 15.), (radius + .001, 15.)):
                with self.subTest(distance=distance):
                    env.reset(seed=42)
                    env.holding = True
                    task.goal = np.zeros(3)

                    def slip(closing):
                        env.holding = False
                        return "clear", False

                    action = np.zeros(4, dtype=np.float32)
                    with patch.object(env, "_inspect", side_effect=slip), \
                            patch.object(task, "get_achieved_goal", return_value=np.array([0., 0., distance])):
                        _, reward, terminated, truncated, info = env.step(action)
                        self.assertEqual(info["drop_event"], bool(cost))
                        self.assertFalse(terminated or truncated or info["place_event"])
                        self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt) - cost)
                        _, reward, _, _, info = env.step(action)
                        self.assertFalse(info["drop_event"])
                        self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt))

    def test_two_separate_losses_in_one_action_are_each_charged_once(self):
        with closing(make_env(release_penalty_mode="off_target_release")) as env:
            env.reset(seed=42)
            task = env.unwrapped.task
            sequence = iter(("grasp", "clear", "grasp", "clear"))

            def regrasp_and_slip(closing):
                event = next(sequence, "clear")
                env.holding = event == "grasp"
                return event, env.holding

            action = np.array([0., 0., 0., -1.], dtype=np.float32)
            with patch.object(env, "_inspect", side_effect=regrasp_and_slip), \
                    patch.object(task, "is_success", return_value=False):
                _, reward, terminated, truncated, info = env.step(action)
            self.assertTrue(info["drop_event"])
            self.assertEqual(info["drop_event_count"], 2)
            self.assertFalse(terminated or truncated or info["holding"] or info["grasp_event"])
            self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt) - 30.)

    def test_only_active_physical_release_outside_goal_is_charged(self):
        cases = (
            # action, object distance relative to the goal tolerance, expected drop cost
            (1., 1.1, 15.), (1., .9, 0.), (0., 1.1, 0.), (-1., 1.1, 0.),
        )
        with closing(make_env()) as env:
            self.assertEqual(env.release_penalty_mode, "gripper_actions")
            task = env.unwrapped.task
            for grip, distance, cost in cases:
                with self.subTest(grip=grip, distance=distance):
                    env.reset(seed=42)
                    env.holding = True
                    action = np.array([0., 0., 0., grip], dtype=np.float32)
                    goal = task.get_goal()
                    position = goal + [0., 0., distance * task.distance_threshold]

                    def lose_grip(closing):
                        env.holding = False
                        return "clear", False

                    with patch.object(env, "_inspect", side_effect=lose_grip), \
                            patch.object(task, "get_achieved_goal", return_value=position):
                        obs, reward, terminated, truncated, info = env.step(action)
                        self.assertTrue(info["grip_lost"])
                        self.assertFalse(terminated or truncated or info["place_event"] or obs["holding"][0])
                        self.assertEqual(info["drop_event"], bool(cost))
                        self.assertEqual(info["drop_event_count"], int(bool(cost)))
                        self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt) - cost)
                        _, reward, _, _, info = env.step(action)
                        self.assertFalse(info["grip_lost"] or info["drop_event"])
                        self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt))

            env.reset(seed=42)
            env.holding = True
            action = np.array([0., 0., 0., 1.], dtype=np.float32)
            with patch.object(env, "_inspect", return_value=("held", True)):
                obs, reward, _, _, info = env.step(action)
            self.assertTrue(obs["holding"][0])
            self.assertFalse(info["drop_event"] or info["grip_lost"])
            self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt))

    def test_dense_distance_and_user_weights_use_executed_time(self):
        weights = RewardWeights(arm=2.0, gripper=3.0, time=4.0, distance=1.7)
        with closing(make_env("PandaPickAndPlaceDense-v3", weights=weights)) as env:
            env.reset(seed=42)
            action = np.array([0.2, 0, 0, -0.5], dtype=np.float32)
            obs, reward, terminated, _, info = env.step(action)
            distance = np.linalg.norm(obs["observation"][:3] - obs["achieved_goal"])
            self.assertFalse(terminated)
            self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt, distance=distance, weights=weights))
            self.assertAlmostEqual(info["distance_cost"], weights.distance * env.sim.dt * distance)
            self.assertAlmostEqual(reward, -sum(info[k] for k in ("arm_cost", "gripper_cost", "time_cost", "distance_cost")))

    def test_first_inner_pad_can_close_but_cannot_push_for_a_long_time(self):
        # Isolate the temporal rule with controlled collision and force readings.
        task = object.__new__(ContactTask)
        task.release_penalty_mode = "off_target_release"
        task.observe_only = False
        task.client = Mock()
        task.robot_id, task.box_id = 1, 2
        task.robot = SimpleNamespace(ee_link=11, get_fingers_width=lambda: 0.04)
        task.box_size = np.full(3, 0.04)
        task.substep_dt = 0.002
        task.pending_origin = None
        task.pending_time = task.unloaded_time = 0.0
        task.holding = False
        q = [0, 0, 0, 1]
        task.client.getBasePositionAndOrientation.return_value = ([0., 0., 0.], q)
        task.client.getLinkState.return_value = ([0., 0., 0.], q)
        left = (None, 1, 2, 9, -1, None, None, (0, 1, 0), -0.0001, 2.0)
        right = (None, 1, 2, 10, -1, None, None, (0, -1, 0), -0.0001, 2.0)
        task.client.getContactPoints.return_value = [left]
        task.client.getClosestPoints.return_value = [left]
        self.assertEqual(task._inspect(True)[0], "closing")
        # A stale manifold from the preceding substep cannot fail a free step.
        task.client.getClosestPoints.return_value = []
        self.assertEqual(task._inspect(False)[0], "clear")
        self.assertIsNone(task.pending_origin)
        task.client.getClosestPoints.return_value = [left]
        self.assertEqual(task._inspect(True)[0], "closing")
        task.client.getClosestPoints.return_value = [left, right]
        task.client.getContactPoints.return_value = [left, right]
        self.assertEqual(task._inspect(True), ("grasp", True))
        self.assertEqual(task._inspect(True), ("held", True))
        task.holding = False
        task.client.getClosestPoints.return_value = [left]
        task.client.getContactPoints.return_value = [left]
        self.assertEqual(task._inspect(True)[0], "closing")
        task.client.getBasePositionAndOrientation.return_value = ([0., 0.004, 0.], q)
        self.assertEqual(task._inspect(True)[0], "collision")
        task.client.getBasePositionAndOrientation.return_value = ([0., 0., 0.], q)
        task.pending_time = 0.081
        self.assertEqual(task._inspect(True)[0], "collision")

    def test_loaded_bilateral_pinch_after_prolonged_single_finger_contact(self):
        # Feed controlled Bullet readings into the real substep/event/reward path.
        with closing(make_env()) as env:
            env.reset(seed=42)
            q = [0., 0., 0., 1.]
            left = (None, 1, 2, 9, -1, None, None, (0, 1, 0), -.0001, 2.)
            right = (None, 1, 2, 10, -1, None, None, (0, -1, 0), -.0001, 2.)
            client = Mock(wraps=env.client)
            client.getLinkState.return_value = ([0., 0., .02], q)
            client.getBasePositionAndOrientation.return_value = ([0., 0., .02], q)
            action = np.array([0., 0., 0., -1.], dtype=np.float32)
            with patch.object(env, "client", client), patch.object(env.robot, "get_fingers_width", return_value=.04):
                client.getClosestPoints.return_value = client.getContactPoints.return_value = [left]
                # Keep the first contact longer than the old 80 ms limit, then
                # move the cube 19 mm, still at table height and now off-center.
                for _ in range(int(.08 / env.sim.dt) + 2):
                    obs, _, _, _, info = env.step(action)
                    self.assertFalse(info["grasp_event"] or obs["holding"][0])
                    self.assertTrue(info["pick_collision"])
                    self.assertEqual(info["pick_collision_cost"], 5.)
                client.getBasePositionAndOrientation.return_value = ([.019, 0., .02], q)
                obs, _, _, _, info = env.step(action)
                self.assertFalse(info["grasp_event"] or obs["holding"][0])
                client.getClosestPoints.return_value = client.getContactPoints.return_value = [left, right]
                client.getClosestPoints.side_effect = [[left]] + [[left, right]] * (env.sim.n_substeps - 1)
                obs, reward, _, _, info = env.step(action)
                self.assertTrue(info["grasp_event"] and obs["holding"][0])
                self.assertFalse(info["collision"])
                self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt, grasp=True))
                client.getClosestPoints.side_effect = None
                _, reward, _, _, info = env.step(action)
                self.assertFalse(info["grasp_event"])
                self.assertAlmostEqual(reward, reward_for_step(action, env.sim.dt))

    def test_grasp_requires_closing_matching_width_and_both_loaded_inner_pads(self):
        with closing(make_env()) as env:
            q = [0., 0., 0., 1.]
            left = (None, 1, 2, 9, -1, None, None, (0, 1, 0), -.0001, 2.)
            right = (None, 1, 2, 10, -1, None, None, (0, -1, 0), -.0001, 2.)
            unweighted_right = (*right[:-1], 0.)
            outer_right = (*right[:7], (0, 1, 0), *right[8:])
            palm = (*left[:3], 8, *left[4:])
            cases = (
                ("idle", [left, right], .04, 0., False),
                ("opening", [left, right], .04, 1., False),
                ("too wide", [left, right], .065, -1., False),
                ("one unloaded", [left, unweighted_right], .04, -1., False),
                ("outer finger", [left, outer_right], .04, -1., True),
                ("palm touching", [left, right, palm], .04, -1., True),
            )
            for label, contacts, width, grip, collision_required in cases:
                with self.subTest(label=label):
                    env.reset(seed=42)
                    client = Mock(wraps=env.client)
                    client.getLinkState.return_value = ([0., 0., .02], q)
                    client.getBasePositionAndOrientation.return_value = ([0., 0., .02], q)
                    client.getClosestPoints.return_value = client.getContactPoints.return_value = contacts
                    action = np.array([0., 0., 0., grip], dtype=np.float32)
                    with patch.object(env, "client", client), patch.object(env.robot, "get_fingers_width", return_value=width):
                        obs, _, _, _, info = env.step(action)
                    self.assertFalse(info["grasp_event"] or obs["holding"][0])
                    if collision_required:
                        self.assertTrue(info["collision"] and info["pick_collision"])

    def test_relabelled_finger_positions_match_loaded_native_fingers(self):
        # Seed 44 stays in a rigid pinch. Seed 43 is held on the native table,
        # but the same offset shoves the unsupported replay box during closure.
        for seed, kept in ((44, 2), (43, 0)):
            with self.subTest(seed=seed), closing(make_env()) as env:
                self.check_loaded_grasp(env, seed, kept)

    def check_loaded_grasp(self, env, seed, kept):
        obs, _ = env.reset(seed=seed)
        teacher = Teacher()
        for _ in range(25):
            action = teacher.act(obs)
            if action[3] < 0:
                break
            obs, _, terminated, truncated, _ = env.step(action)
            self.assertFalse(terminated or truncated)
        else:
            self.fail("Teacher did not reach the pregrasp pose")

        hand, quat = env.client.getLinkState(env.robot_id, env.robot.ee_link, computeForwardKinematics=True)[:2]
        cube, cube_quat = env.client.getBasePositionAndOrientation(env.box_id)
        dt = env.sim.dt
        predicted = loaded_finger_positions(hand, quat, cube, Rotation.from_quat(cube_quat),
                                            obs["object_size"], obs["observation"][6], [dt, dt])
        self.assertEqual(predicted.shape, (kept, 2))
        physical_widths = []
        for step in range(2):
            obs, _, terminated, truncated, info = env.step(np.array([0, 0, 0, -1], dtype=np.float32))
            self.assertFalse(terminated or truncated)
            self.assertEqual(info["grasp_event"], step == 0)
            self.assertTrue(info["holding"])
            self.assertEqual(info["step_duration"], dt)
            physical_widths.append(obs["observation"][6])

        if kept:
            widths = predicted.sum(axis=1)
            np.testing.assert_allclose(widths, physical_widths, atol=.0005, rtol=0)
            self.assertLess(widths[1], widths[0])

    def test_physical_grasp_pays_once_and_still_allows_transport(self):
        with closing(make_env()) as env:
            obs, _ = env.reset(seed=42)
            teacher = Teacher()
            grasps = places = 0
            trace = []
            for step in range(50):
                action = teacher.act(obs)
                trace.append(action.copy())
                obs, reward, terminated, truncated, info = env.step(action)
                self.assertFalse(info["collision"])
                self.assertAlmostEqual(reward, reward_for_step(action, info["step_duration"],
                                       grasp=info["grasp_event"], placed=info["place_event"]))
                grasps += info["grasp_event"]
                places += info["place_event"]
                if info["grasp_event"]:
                    grasp_step = len(trace)
                if terminated or truncated:
                    break
            self.assertEqual((grasps, places), (1, 1))
            self.assertTrue(info["is_success"] and info["holding"])
        # Replay the same dynamics, changing only the task deadline. A grasp on
        # the last action earns both events; a completed placement takes precedence.
        for horizon, expected_grasp in ((grasp_step, True), (len(trace), False)):
            with self.subTest(horizon=horizon), closing(ContactTask(make_env(native=True), episode_horizon=horizon)) as env:
                env.reset(seed=42)
                for action in trace[:horizon]:
                    _, reward, terminated, truncated, info = env.step(action)
                self.assertTrue(terminated)
                self.assertFalse(truncated or info["collision"])
                self.assertEqual(info["timeout"], expected_grasp)
                self.assertEqual(info["grasp_event"], expected_grasp)
                self.assertEqual(info["place_event"], not expected_grasp)
                expected = reward_for_step(action, info["step_duration"], timeout=expected_grasp,
                                           grasp=expected_grasp, placed=not expected_grasp)
                self.assertAlmostEqual(reward, expected)


if __name__ == "__main__":
    unittest.main()
