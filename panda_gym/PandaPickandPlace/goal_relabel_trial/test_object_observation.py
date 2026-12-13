import unittest
from contextlib import closing
from unittest.mock import patch

import numpy as np
import pybullet

if __package__:
    from .object_observation import make_env
    from .train import encode
else:
    from object_observation import make_env
    from train import encode


class ObjectDimensionsTests(unittest.TestCase):
    def test_sparse_and_dense_observation_spaces_match_reset_and_step(self):
        for env_id in ("PandaPickAndPlace-v3", "PandaPickAndPlaceDense-v3"):
            with self.subTest(env=env_id), closing(make_env(env_id)) as env:
                initial, _ = env.reset(seed=42)
                nxt, *_ = env.step(np.zeros(4, dtype=np.float32))
                for step, obs in enumerate((initial, nxt)):
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertEqual(obs["object_size"].dtype, np.float32)
                    np.testing.assert_array_equal(obs["object_size"], np.full(3, 0.04, dtype=np.float32))
                    self.assertEqual(obs["episode_progress"].dtype, np.float32)
                    np.testing.assert_array_equal(obs["episode_progress"], np.array([step / env.episode_horizon], dtype=np.float32))
                self.assertFalse(np.shares_memory(initial["object_size"], nxt["object_size"]))

    def test_rotated_cuboid_reports_full_body_frame_lengths(self):
        with closing(make_env(native=True)) as env:
            obs, _ = env.reset(seed=42)
            sim = env.unwrapped.sim
            client = sim.physics_client
            shape = client.createCollisionShape(pybullet.GEOM_BOX, halfExtents=[0.01, 0.02, 0.03])
            body = client.createMultiBody(baseCollisionShapeIndex=shape, basePosition=[1, 1, 1],
                                          baseOrientation=pybullet.getQuaternionFromEuler([0.3, 0.7, 0.4]))
            with patch.dict(sim._bodies_idx, object=body):
                actual = env.observation(obs)["object_size"]
            np.testing.assert_allclose(actual, [0.02, 0.04, 0.06])
            aabb = np.array(client.getAABB(body))
            self.assertFalse(np.allclose(actual, aabb[1] - aabb[0]))

    def test_grasp_bit_is_independent_of_position_scale_and_task_clock(self):
        with closing(make_env()) as env:
            sized, _ = env.reset(seed=42)
        positions = .1 * np.concatenate((sized["observation"], sized["desired_goal"]))
        for held in (False, True):
            obs = dict(sized, holding=np.array([held], dtype=np.int8), episode_progress=np.array([.5]))
            expected = np.concatenate((positions, [held], obs["object_size"], [.5])).astype(np.float32)
            np.testing.assert_array_equal(encode(obs), expected)
        without_clock = {key: value for key, value in sized.items() if key != "episode_progress"}
        with self.assertRaisesRegex(KeyError, "episode_progress"):
            encode(without_clock)
        for value in ([-.01], [1.01], [np.nan], [0, 1]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "episode_progress"):
                encode(dict(sized, episode_progress=value))
