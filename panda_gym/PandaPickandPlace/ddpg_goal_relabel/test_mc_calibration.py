import sys
import unittest
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.mc_calibration import MCBatch, collect_mc_batch, concat_mc_batches, evaluate_mc, heldout_seeds
from goal_relabel_trial.action_bounds import action_bounds
from goal_relabel_trial.object_observation import make_env
from goal_relabel_trial.reward_rules import DEFAULT_RELEASE_PENALTY_MODE, DEFAULT_WEIGHTS
from goal_relabel_trial.train import Scene, encode


class ConstantActor(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.command = torch.nn.Parameter(torch.tensor(value, dtype=torch.float32))

    def forward(self, state):
        return self.command.clamp(*action_bounds(state))


class Twin:
    device = "cuda:0"

    def predict_q(self, state, action):
        return action[:, 0], action[:, 1]


def collect(actor, **kwargs):
    return collect_mc_batch(actor, gamma=.9, env_id="PandaPickAndPlace-v3", weights=DEFAULT_WEIGHTS,
                            episode_horizon=6, release_penalty_mode=DEFAULT_RELEASE_PENALTY_MODE,
                            head_geometry="both", **kwargs)


@unittest.skipUnless(torch.cuda.is_available(), "MC policy inference requires CUDA")
class MCCalibrationTests(unittest.TestCase):
    def test_return_is_measured_to_terminal_from_same_physics_and_legal_action(self):
        actor = ConstantActor([0., 0., 0., -.4]).cuda()
        prefix = [np.zeros(4, dtype=np.float32)]
        batch = collect(actor, seeds=[7], aligned_seeds=[7], state_steps=[1], prefixes={7: prefix})
        self.assertIn("actor", batch.action_kinds)
        self.assertIn("open", batch.action_kinds)
        self.assertEqual(len(batch.groups), len(set(map(tuple, batch.actions))))
        self.assertEqual(len(set(batch.groups)), 1)
        event_counts = []
        with torch.inference_mode():
            for state, command, expected in zip(batch.states, batch.actions, batch.returns):
                with closing(make_env(episode_horizon=6)) as env:
                    scene = Scene(env, 7, 1, aligned_start_probability=1.)
                    self.assertEqual(scene.start_kind, "aligned")
                    obs, *_ = env.step(prefix[0])
                    np.testing.assert_array_equal(state, encode(obs, head_geometry="both"))
                    lo, hi = action_bounds(torch.as_tensor(state))
                    self.assertTrue(np.all(lo.numpy() <= command) and np.all(command <= hi.numpy()))
                    outcome = 0.
                    grasps = 0
                    for i in range(5):
                        if i:
                            tensor = torch.as_tensor(encode(obs, head_geometry="both"), device="cuda:0")
                            command = actor(tensor).cpu().numpy()
                        obs, reward, terminated, truncated, info = env.step(command)
                        outcome += .9 ** i * reward
                        grasps += int(info["grasp_event"])
                        if terminated or truncated:
                            break
                    self.assertTrue(terminated or truncated)
                    self.assertAlmostEqual(expected, outcome, places=5)
                    event_counts.append(grasps)
        self.assertTrue(any(event_counts))

    def test_fixed_heldout_states_do_not_move_with_the_actor(self):
        actor_a = ConstantActor([.4, .4, .4, 0.]).cuda()
        actor_b = ConstantActor([-.5, 0., 0., -.4]).cuda()
        seeds = heldout_seeds(2)
        self.assertEqual(seeds, heldout_seeds(4)[:2])
        a = collect(actor_a, seeds=seeds, aligned_seeds=seeds[1:], state_steps=(2,))
        b = collect(actor_b, seeds=seeds, aligned_seeds=seeds[1:], state_steps=(2,))
        stationary = np.flatnonzero(a.action_kinds == "stationary_close")
        self.assertEqual(len(stationary), 2)
        for i in stationary:
            low, high = action_bounds(torch.as_tensor(a.states[i]))
            expected = np.clip(np.array([0., 0., 0., low[3].item()]), low.numpy(), high.numpy())
            np.testing.assert_array_equal(a.actions[i], expected.astype(np.float32))
        self.assertEqual(len(np.unique(a.groups)), 2)
        np.testing.assert_array_equal(np.unique(a.groups), np.unique(b.groups))
        for g in np.unique(a.groups):
            np.testing.assert_array_equal(a.states[a.groups == g][0], b.states[b.groups == g][0])
        restored = MCBatch(**asdict(a))
        joined = concat_mc_batches([restored, b])
        self.assertEqual(len(joined.actions), len(a.actions) + len(b.actions))
        empty = collect(actor_a, seeds=[])
        self.assertEqual(empty.states.shape, (0, 39))
        self.assertEqual(evaluate_mc(Twin(), empty)["ranking_pairs"], 0)
        np.testing.assert_array_equal(concat_mc_batches([a, empty]).actions, a.actions)

    def test_within_state_rankings_exclude_return_ties_and_count_prediction_ties(self):
        actions = np.array([[1., 0.], [3., 1.], [7., 1.], [4., 8.], [4., 3.]], dtype=np.float32)
        batch = MCBatch(np.zeros((5, 39), np.float32), actions, np.array([0., 1., 1., 0., 3.]),
                        np.array([0, 0, 0, 1, 1]), np.array(["actor"] * 5))
        for critic in (Twin(), Twin().predict_q):
            metrics = evaluate_mc(critic, batch)
            q1 = metrics["q1"]
            self.assertEqual((q1["ranking_pairs"], q1["return_ties"], q1["prediction_ties"]), (3, 1, 1))
            self.assertEqual((q1["ranking_correct"], q1["ranked_states"], q1["ranking_accuracy"]), (2, 2, .5))
            self.assertEqual(metrics["mae"], metrics["min"]["mae"])
            self.assertAlmostEqual(metrics["mae"], abs(np.min(actions, axis=1) - batch.returns).mean())


if __name__ == "__main__":
    unittest.main()
