import unittest
from contextlib import closing
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import panda_gym  # Registers PandaPickAndPlace-v3.
from panda_gym.envs.robots.panda import Panda
from scipy.spatial.transform import Rotation, Slerp

from grasp_clearance import (first_open_collision, first_open_collision_hit, forbidden_contacts,
                             forbidden_links, loaded_finger_positions, open_sweep_is_clear, opening_width)


BOX = np.full(3, 0.04)
DOWN = Rotation.from_quat([1, 0, 0, 0])
IDENTITY = Rotation.identity()
CENTER = np.array([0.0, 0.0, 0.02])


def check(poses, orientations=None, cube=CENTER, rotation=IDENTITY, size=BOX):
    quats = (np.tile(DOWN.as_quat(), (len(poses), 1)) if orientations is None else orientations)
    return open_sweep_is_clear(poses, quats, cube, rotation, size)


class OpenHandSweepTests(unittest.TestCase):
    def test_bounded_close_drives_loaded_fingers_to_zero_target_on_every_action(self):
        commands = []
        native_set_action = Panda.set_action

        def capture(robot, action):
            commands.append((robot.get_fingers_width(), float(action[3])))
            return native_set_action(robot, action)

        with patch.object(Panda, "set_action", capture):
            joints = loaded_finger_positions(CENTER, DOWN.as_quat(), CENTER, IDENTITY, BOX,
                                             .08, [.04] * 3, bounded_actions=True)
        self.assertEqual(joints.shape, (3, 2))
        widths, increments = np.asarray(commands).T
        np.testing.assert_allclose(widths, [.08, *joints[:-1].sum(axis=1)], atol=1e-7)
        np.testing.assert_allclose(widths + .2 * increments, 0., atol=1e-8)
        self.assertTrue(np.all(increments < 0))

    def test_vertical_approach_and_single_centered_pose(self):
        self.assertTrue(check([[0, 0, 0.16], CENTER]))
        self.assertTrue(check([CENTER]))

    def test_loaded_fingers_do_not_inherit_the_previous_trajectory(self):
        def close_on(cube, durations):
            return loaded_finger_positions(CENTER, DOWN.as_quat(), cube, IDENTITY, BOX, .08, durations)

        reference = close_on(CENTER, [.04, .04])
        self.assertEqual(reference.shape, (2, 2))
        missed = close_on(CENTER + [.15, 0, 0], [.039])
        self.assertEqual(missed.shape, (0, 2))
        self.assertTrue(check([CENTER]))
        np.testing.assert_allclose(close_on(CENTER, [.04, .04]), reference, rtol=0, atol=1e-6)

    def test_palm_and_individual_fingers(self):
        for offset in ([0, 0, 0.09], [0, 0.05, 0], [0, -0.05, 0]):
            with self.subTest(offset=offset):
                self.assertFalse(check([CENTER], cube=CENTER + offset))

    def test_finger_tip_uses_the_sloping_collision_mesh(self):
        # Inside the finger's overall AABB; the outer distal corner is empty.
        self.assertTrue(check([[0, 0, 0]], [[0, 0, 0, 1]], cube=[0, 0.06, 0.003],
                              size=[0.003] * 3))

    def test_translation_crosses_a_finger_only_between_samples(self):
        poses = [[0, 0.12, 0.02], [0, 0, 0.02]]
        for p in poses:
            self.assertTrue(check([p]))
        self.assertFalse(check(poses))

    def test_orientation_only_intermediate_collision(self):
        cube = CENTER + [0, 0.046, 0]
        quats = (Rotation.from_euler("z", [-60, 60], degrees=True) * DOWN).as_quat()
        for q in quats:
            self.assertTrue(check([CENTER], [q], cube=cube, size=[0.008] * 3))
        self.assertFalse(check([CENTER, CENTER], quats, cube=cube, size=[0.008] * 3))
        self.assertFalse(check([CENTER, CENTER], [quats[0], -quats[1]], cube=cube, size=[0.008] * 3))

    def test_non_cubic_local_size_and_rotation(self):
        size = [0.025, 0.094, 0.02]
        self.assertFalse(check([CENTER], size=size))
        self.assertTrue(check([CENTER], rotation=Rotation.from_euler("z", 90, degrees=True), size=size))

    def test_exact_links_with_symmetric_and_asymmetric_openings(self):
        def links(width, size=BOX, rotation=IDENTITY):
            return forbidden_links(CENTER, DOWN.as_quat(), width, CENTER, rotation, size)
        self.assertEqual(links(0.08), frozenset())
        self.assertEqual(links((0.012, 0.04)), {9})
        self.assertEqual(links((0.04, 0.012)), {10})
        self.assertEqual(links(0.04), {9, 10})
        # A sweep always restores full opening after measured-aperture queries.
        self.assertTrue(check([CENTER]))
        self.assertEqual(links(0.08, size=(0.025, 0.094, 0.02)), {9, 10})
        self.assertEqual(links(0.08, size=(0.025, 0.094, 0.02),
                               rotation=Rotation.from_euler("z", 90, degrees=True)), frozenset())
        self.assertEqual(forbidden_links(CENTER, DOWN.as_quat(), 0.08, CENTER + [0, 0, .09], IDENTITY, BOX), {8})

    def test_partial_width_selects_different_geometry_and_checks_start_contact(self):
        qs = [DOWN.as_quat()] * 2
        args = ([CENTER, CENTER], qs, CENTER, IDENTITY, BOX)
        self.assertTrue(open_sweep_is_clear(*args))
        widths = [.02, opening_width(.02, .04)]
        self.assertFalse(open_sweep_is_clear(*args, apertures=widths))
        self.assertEqual(first_open_collision_hit(*args, apertures=widths), (0, 0.0))

    def test_finger_motion_alone_has_an_interior_witness_at_servo_time(self):
        q = DOWN.as_quat()
        box = CENTER + [0, .03, 0]
        size = np.full(3, .003)
        for duration in (.02, .04):
            with self.subTest(duration=duration):
                final = opening_width(0., duration)
                args = ([CENTER] * 3, [q] * 3, box, IDENTITY, size)
                widths = [0., 0., final]
                times = [.04, duration]
                self.assertFalse(forbidden_links(CENTER, q, 0., box, IDENTITY, size))
                self.assertFalse(open_sweep_is_clear(*args, apertures=widths, durations=times))
                ix, fraction = first_open_collision_hit(*args, apertures=widths, durations=times)
                self.assertEqual(ix, 1)
                # The 10% servo gain yields these physical substep apertures;
                # uniform linear interpolation of endpoint widths misses this first hit.
                hit_time = fraction * duration
                width = .08 * (1 - .9 ** (hit_time / .002))
                self.assertTrue(forbidden_links(CENTER, q, width, box, IDENTITY, size))
                self.assertFalse(forbidden_links(CENTER, q, final * fraction, box, IDENTITY, size))
                before_width = .08 * (1 - .9 ** ((hit_time - .00015) / .002))
                self.assertFalse(forbidden_links(CENTER, q, before_width, box, IDENTITY, size))
                if duration == .04:
                    self.assertFalse(forbidden_links(CENTER, q, final, box, IDENTITY, size))

    def test_sweep_validates_apertures_and_segment_durations(self):
        args = ([CENTER] * 2, [DOWN.as_quat()] * 2, CENTER, IDENTITY, BOX)
        for widths, durations in (([0.], [.04]), ([.09, .09], [.04]), ([0., .05], [0.]),
                                  ([0., .05], [np.nan]), ([0., .05], [.04, .04])):
            with self.subTest(widths=widths, durations=durations), self.assertRaises(ValueError):
                open_sweep_is_clear(*args, apertures=widths, durations=durations)

    def test_positive_submillimeter_clearance_never_becomes_a_contact(self):
        pos = CENTER + [0, 0.01875, 0]
        q = DOWN.as_quat()
        self.assertFalse(check([pos]))  # positive gap within the 0.25 mm safety allowance
        self.assertEqual(forbidden_links(pos, q, 0.08, CENTER, IDENTITY, BOX), frozenset())
        self.assertIsNone(first_open_collision([pos, pos], [q, q], CENTER, IDENTITY, BOX))
        self.assertIsNone(first_open_collision_hit([pos, pos], [q, q], CENTER, IDENTITY, BOX))

    def test_witness_time_matches_mesh_overlap_and_first_crossed_segment(self):
        q = DOWN.as_quat()
        positions = np.array([CENTER + [0, .14, 0], CENTER + [0, .12, 0], CENTER, CENTER + [0, -.12, 0]])
        quats = np.repeat([q], len(positions), axis=0)
        self.assertTrue(all(check([pos]) for pos in positions))
        i, fraction = first_open_collision_hit(positions, quats, CENTER, IDENTITY, BOX)
        self.assertEqual(i, 1)
        self.assertEqual(first_open_collision(positions, quats, CENTER, IDENTITY, BOX), i)
        self.assertTrue(0 < fraction < 1)
        pos = (1 - fraction) * positions[i] + fraction * positions[i + 1]
        self.assertTrue(forbidden_links(pos, q, 0.08, CENTER, IDENTITY, BOX))
        self.assertIsNone(first_open_collision_hit([pos], [q], CENTER, IDENTITY, BOX))
        self.assertEqual(first_open_collision_hit([pos, CENTER], [q, q], CENTER, IDENTITY, BOX), (0, 0.0))

    def test_orientation_witness_and_safe_endpoints(self):
        cube = CENTER + [0, .046, 0]
        size = np.full(3, .008)
        rotations = Rotation.from_euler("z", [-60, 60], degrees=True) * DOWN
        i, fraction = first_open_collision_hit([CENTER, CENTER], rotations.as_quat(), cube, IDENTITY, size)
        self.assertEqual(i, 0)
        self.assertTrue(0 < fraction < 1)
        q = Slerp([0, 1], rotations)(fraction).as_quat()
        self.assertTrue(forbidden_links(CENTER, q, .08, cube, IDENTITY, size))

    def test_contact_points_normals_and_signed_distance_against_live_bullet(self):
        with closing(gym.make("PandaPickAndPlace-v3", renderer="Tiny")) as env:
            env.reset(seed=92)
            robot = env.unwrapped.robot
            sim = robot.sim
            client = sim.physics_client
            body = sim._bodies_idx[robot.body_name]
            joints = (.025, .017)
            for joint, value in zip(robot.fingers_indices, joints):
                client.resetJointState(body, int(joint), value)
            # Move the whole real robot; its world frame differs from the private query client.
            base_quat = Rotation.from_euler("xyz", [.25, -.36, .44]).as_quat()
            client.resetBasePositionAndOrientation(body, [.15, .16, .18], base_quat)
            pos, quat = client.getLinkState(body, 11, computeForwardKinematics=True)[:2]
            hand_rot = Rotation.from_quat(quat)
            cube = pos + hand_rot.apply([.001, -.003, .002])
            cube_rot = hand_rot * Rotation.from_euler("xyz", [.09, -.12, .17])
            sim.set_base_pose("object", cube, cube_rot.as_quat())
            actual = client.getClosestPoints(body, sim._bodies_idx["object"], 0.00025)
            native = {row[3]: row for row in actual if row[3] in (8, 9, 10) and row[8] <= 0}
            found = {row[3]: row for row in forbidden_contacts(pos, quat, joints, cube, cube_rot, BOX)}
            self.assertTrue(native)
            self.assertEqual(found.keys(), native.keys())
            for link in native:
                # Positions on A/B, normal on B and signed penetration distance.
                for field in (5, 6, 7, 8):
                    np.testing.assert_allclose(found[link][field], native[link][field], atol=1e-7)

    def test_clear_random_paths_against_native_robot_collision_links(self):
        """Independently move the robot base in the real environment at dense time samples."""
        rng = np.random.default_rng(42)
        accepted = rejected = 0
        with closing(gym.make("PandaPickAndPlace-v3", renderer="Tiny")) as env:
            env.reset(seed=101)
            robot = env.unwrapped.robot
            sim = robot.sim
            client = sim.physics_client
            body = sim._bodies_idx[robot.body_name]
            for finger in robot.fingers_indices:
                client.resetJointState(body, int(finger), 0.04)
            hand_pos, hand_quat = client.getLinkState(body, 11, computeForwardKinematics=True)[:2]
            base_pos, base_quat = client.getBasePositionAndOrientation(body)
            hand_rot = Rotation.from_quat(hand_quat)
            base_offset = hand_rot.inv().apply(np.array(base_pos) - hand_pos)
            base_rotation = hand_rot.inv() * Rotation.from_quat(base_quat)
            times = np.linspace(0, 1, 41)
            for _ in range(48):
                cube_rot = Rotation.from_euler("xyz", rng.uniform(-0.3, 0.3, 3))
                sim.set_base_pose("object", CENTER, cube_rot.as_quat())
                positions = CENTER + rng.uniform([-0.10, -0.10, -0.01], [0.10, 0.10, 0.13], (2, 3))
                rotations = Rotation.from_euler("xyz", rng.uniform(-0.7, 0.7, (2, 3))) * DOWN
                if not check(positions, rotations.as_quat(), rotation=cube_rot):
                    rejected += 1
                    continue
                accepted += 1
                for t, rot in zip(times, Slerp([0, 1], rotations)(times)):
                    pos = (1 - t) * positions[0] + t * positions[1]
                    client.resetBasePositionAndOrientation(body, pos + rot.apply(base_offset),
                                                           (rot * base_rotation).as_quat())
                    actual = client.getLinkState(body, 11, computeForwardKinematics=True)[0]
                    np.testing.assert_allclose(actual, pos, atol=1e-6)
                    contacts = client.getClosestPoints(body, sim._bodies_idx["object"], 0.0)
                    self.assertFalse(any(c[3] in (8, 9, 10) for c in contacts))
        self.assertGreater(accepted, 10)
        self.assertGreater(rejected, 0)


if __name__ == "__main__":
    unittest.main()
