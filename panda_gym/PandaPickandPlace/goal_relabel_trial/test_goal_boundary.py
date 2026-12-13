"""Goal radius and collision-free full-object outline in Panda Gym."""

import unittest
from contextlib import closing
from unittest.mock import patch

import numpy as np

if __package__:
    from .goal_boundary import boundary_mesh
    from .object_observation import make_env
else:
    from goal_boundary import boundary_mesh
    from object_observation import make_env


class GoalBoundaryTests(unittest.TestCase):
    def test_radius_is_euclidean_and_strict(self):
        for env_id in ("PandaPickAndPlace-v3", "PandaPickAndPlaceDense-v3"):
            with self.subTest(env_id=env_id), closing(make_env(env_id, goal_tolerance=0.01)) as env:
                env.reset(seed=8)
                task = env.unwrapped.task
                for delta, success in [([0, 0, .00999], True), ([.01, 0, 0], False), ([.008, .008, 0], False)]:
                    self.assertEqual(bool(task.is_success(np.array(delta), np.zeros(3))), success)

    def test_seams_trace_faces_expanded_by_one_centimeter(self):
        for size in ([.04, .04, .04], [.03, .04, .05]):
            vertices, indices = boundary_mesh(size, .01)
            self.assertTrue(np.all((0 <= indices) & (indices < len(vertices))))
            centers = vertices.reshape(-1, 8, 3).mean(axis=1)
            np.testing.assert_allclose(np.ptp(centers, axis=0), np.array(size) + .02)
            outside = np.maximum(np.abs(centers) - np.array(size) / 2, 0)
            np.testing.assert_allclose(np.linalg.norm(outside, axis=1), .01)

    def test_rendered_boundary_is_reused_and_has_no_physics(self):
        with closing(make_env(goal_tolerance=.01)) as env:
            sim, client = env.sim, env.client
            initial, _ = env.reset(seed=21)
            self.assertIsNone(env.env.goal_boundary)
            count = client.getNumBodies()
            # Exercise the live display code in a headless client.
            with patch.object(sim, "render_mode", "human"):
                shown, _ = env.reset(seed=21)
                for key in initial:
                    np.testing.assert_allclose(shown[key], initial[key])
                marker = env.env.goal_boundary.body_id
                self.assertFalse(client.getCollisionShapeData(marker, -1))
                quat = client.getQuaternionFromEuler([0.1, 0.3, 0.5])
                client.resetBasePositionAndOrientation(env.box_id, shown["achieved_goal"], quat)
                env.env.goal_boundary.sync()
                pos, rotation = client.getBasePositionAndOrientation(marker)
                np.testing.assert_allclose(pos, shown["desired_goal"])
                np.testing.assert_allclose(rotation, quat)
                after, _ = env.reset(seed=22)
                self.assertEqual(count + 1, client.getNumBodies())
                np.testing.assert_allclose(client.getBasePositionAndOrientation(marker)[0], after["desired_goal"])

    def test_invalid_tolerance(self):
        for tolerance in (0, -.01, np.inf, np.nan, 1.0):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                make_env(goal_tolerance=tolerance)


if __name__ == "__main__":
    unittest.main()
