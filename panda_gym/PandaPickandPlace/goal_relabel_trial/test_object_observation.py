import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pybullet
import torch

if __package__:
    from .object_observation import make_env
    from .train import Actor, encode, load_policy
else:
    from object_observation import make_env
    from train import Actor, encode, load_policy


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

    def test_checkpoint_layout_selects_the_matching_policy_inputs(self):
        with closing(make_env()) as env:
            sized, _ = env.reset(seed=42)
        sized = dict(sized, holding=np.ones(1, dtype=np.int8),
                     object_size=np.array([.03, .04, .05], dtype=np.float32),
                     episode_progress=np.array([.5], dtype=np.float32))
        original = {key: value for key, value in sized.items() if key != "object_size"}
        no_clock = {key: value for key, value in sized.items() if key != "episode_progress"}
        absolute = np.concatenate((sized["observation"], sized["desired_goal"]))
        old_pick = .1 * np.concatenate((absolute, [True, False]))
        old_place = .1 * np.concatenate((absolute, [False, True]))
        size = sized["object_size"]
        progress = sized["episode_progress"]
        delta_object = (sized["achieved_goal"] - sized["observation"][:3]) / .05
        delta_goal = (sized["desired_goal"] - sized["achieved_goal"]) / .05
        # Two 27-input actors interpret the final five features differently.
        cases = [
            ("legacy24", original, old_pick, {}),
            ("legacy27", no_clock, np.r_[old_pick, size], {}),
            ("legacy28", sized, np.r_[old_pick, size, progress], {}),
            ("contact28", sized, np.r_[old_place, size, progress], {"phase_source": "holding"}),
            ("legacy33", no_clock, np.r_[old_pick, size, delta_object, delta_goal], {}),
            ("grasp27", sized, np.r_[.1 * absolute, 1., size, progress],
             {"observation_layout": "grasp_bit_size_time", "phase_source": "holding"}),
        ]
        with tempfile.TemporaryDirectory() as work:
            for name, obs, expected, metadata in cases:
                with self.subTest(name=name):
                    actor = Actor(len(expected), action_head="layer_norm_tanh").eval()
                    path = Path(work) / f"{name}.pt"
                    checkpoint = {"actor": actor.state_dict(), "reward": "sparse", "synthetic": False, **metadata}
                    if name != "legacy24":
                        checkpoint["state_dim"] = len(expected)
                    torch.save(checkpoint, path)
                    policy = load_policy(path)
                    expected = torch.from_numpy(expected.astype(np.float32))[None]
                    target = actor(expected)[0][0].detach().numpy()
                    np.testing.assert_array_equal(policy(obs), target)
                    if name != "legacy24":
                        with self.assertRaisesRegex(KeyError, "object_size"):
                            policy(original)
                        with self.assertRaisesRegex(ValueError, "positive"):
                            policy(dict(sized, object_size=np.array([0.0, 0.04, 0.04])))


if __name__ == "__main__":
    unittest.main()
