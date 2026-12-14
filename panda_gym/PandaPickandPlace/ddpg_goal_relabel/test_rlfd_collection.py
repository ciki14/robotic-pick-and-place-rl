import json
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.agent import DDPG
from ddpg_goal_relabel.pick_demo import DEFAULT_RLFD_OPEN_RADIUS, ready_for_handoff, scripted_approach_action
from ddpg_goal_relabel.train import OPEN_APPROACH_STRATEGY, RLFD_STRATEGY, XYZ_APPROACH_STRATEGY, main
from goal_relabel_trial.action_bounds import action_bounds, bounds_numpy
from goal_relabel_trial.object_observation import make_env
from goal_relabel_trial.reward_rules import RewardWeights, reward_for_step
from goal_relabel_trial.synthetic import GOAL_RADIUS
from goal_relabel_trial.train import Scene, encode
from goal_relabel_trial.training_resume import load_resume, save_resume


def collect(directory, steps, horizon, probability, *options):
    main(["--out", str(directory), "--device", "cuda:0", "--seed", "42",
          "--steps", str(steps), "--episode-horizon", str(horizon),
          "--buffer-size", "128", "--batch-size", "4", "--pick-demo-max-grasps", "1",
          "--pick-demo-probability", str(probability), *options])
    return load_resume(directory, "DDPG")


def json_rows(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


@unittest.skipUnless(torch.cuda.is_available(), "DDPG integration requires CUDA")
class RLfDCollectionTests(unittest.TestCase):
    def test_no_assistance_means_no_script_and_no_aligned_reset(self):
        cases = (  # Initial probability, annealing horizon, optional CLI multiplier, reset kind
            (0., 500, 1., "natural"),
            (1., 0, 1., "natural"),
            (1., 500, 0., "natural"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for n, (aligned, duration, probability, kind) in enumerate(cases):
                with self.subTest(case=n):
                    snapshot = collect(Path(tmp) / str(n), 1, 8, probability, "--no-synthetic",
                                       "--aligned-start-probability", str(aligned),
                                       "--aligned-start-anneal-episodes", str(duration))
                    self.assertEqual(snapshot["scene"]["start_kind"], kind)
                    self.assertFalse(snapshot["scene"]["pick_demo_selected"])
                    self.assertEqual(len(snapshot["replay"]["demo_slots"]), 0)
                    self.assertEqual(snapshot["progress"]["pick_demo_attempts"], 0)

    def test_timeout_keeps_unsuccessful_demonstration_and_annealing_ends_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            snapshot = collect(path, 2, 1, 1, "--no-synthetic", "--aligned-start-probability", "1",
                               "--aligned-start-anneal-episodes", "1")
            demo, natural = json_rows(path / "progress.jsonl")
        self.assertTrue(demo["timeout"] and demo["pick_demo_selected"])
        self.assertFalse(demo["events"]["grasped"])
        self.assertEqual(demo["start_kind"], "assisted")
        self.assertIsNone(demo["handoff_step"])
        self.assertEqual(natural["start_kind"], "natural")
        self.assertFalse(natural["pick_demo_selected"])
        progress, replay = snapshot["progress"], snapshot["replay"]
        self.assertEqual((progress["pick_demo_attempts"], progress["approach_handoffs"]), (1, 0))
        self.assertLessEqual(replay["columns"][2][0], -25)
        np.testing.assert_array_equal(replay["demo_slots"], replay["real_fifo"][:1])
        self.assertEqual(len(replay["real_fifo"]), 2)
        self.assertEqual(replay["her_fifo"], [])

    def test_guided_policy_can_close_early_and_replay_stores_the_actual_commands(self):
        commands = []

        def open_then_close(agent, state, noise):
            low, high = action_bounds(torch.from_numpy(state))
            grip = low[3] if commands else high[3]
            commands.append(np.array([0., 0., 0., float(grip)], dtype=np.float32))
            return commands[-1]

        with tempfile.TemporaryDirectory() as tmp, patch.object(DDPG, "act", open_then_close):
            path = Path(tmp)
            snapshot = collect(path, 2, 20, 1., "--aligned-start-probability", "1",
                               "--aligned-hold-closed-probability", "1", "--actor-logit-l2", ".002")
            config = json.loads((path / "config.json").read_text())
        self.assertEqual(snapshot["her_strategy"], XYZ_APPROACH_STRATEGY)
        self.assertEqual(snapshot["actor_logit_l2"], .002)
        self.assertEqual(config["actor_logit_l2"], .002)
        self.assertEqual(len(commands), 2)
        self.assertEqual(len(snapshot["replay"]["demo_slots"]), 2)
        actual = snapshot["replay"]["columns"][1]
        np.testing.assert_array_equal(actual[:, 3], np.array(commands)[:, 3])
        np.testing.assert_array_equal(actual, snapshot["scene"]["resume_actions"])
        self.assertGreater(actual[0, 3], 0.)
        self.assertLess(actual[1, 3], 0.)
        self.assertGreater(np.linalg.norm(actual[0, :3]), 0.)
        self.assertFalse(snapshot["scene"]["force_hold_active"])

    def test_pre_radius_xyz_resume_keeps_policy_jaw_commands_near_the_cube(self):
        def close(agent, state, noise):
            low, _ = action_bounds(torch.from_numpy(state))
            return np.array([0., 0., 0., float(low[3])], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp, patch.object(DDPG, "act", close):
            path = Path(tmp)
            saved = collect(path, 1, 24, 1., "--aligned-start-probability", "1", "--rlfd-open-radius", "0")
            config = json.loads((path / "config.json").read_text())
            del config["rlfd_open_radius"], saved["rlfd_open_radius"], saved["scene"]["demo_open_steps"]
            (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            save_resume(path, "DDPG", saved)
            main(["--resume", str(path), "--steps", "4"])
            result = load_resume(path, "DDPG")
        self.assertEqual(result["rlfd_open_radius"], 0.)
        self.assertEqual(result["scene"]["demo_open_steps"], 0)
        states, actions = result["replay"]["columns"][:2]
        self.assertLess(np.linalg.norm(states[-1, :3] - states[-1, 7:10]), DEFAULT_RLFD_OPEN_RADIUS / 10)
        low, _ = action_bounds(torch.from_numpy(states))
        np.testing.assert_array_equal(actions[:, 3], low[:, 3].numpy())

    def test_legacy_resume_mid_demo_matches_uninterrupted_collection_and_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            full, split = Path(tmp) / "full", Path(tmp) / "split"
            options = ("--aligned-start-probability", "1", "--aligned-hold-closed-probability", "1")
            with patch("ddpg_goal_relabel.train.DEFAULT_STRATEGY", OPEN_APPROACH_STRATEGY):
                baseline = collect(full, 17, 24, 1, *options, "--actor-logit-l2", "0")
                before = collect(split, 1, 24, 1, *options, "--actor-logit-l2", "0")
            config = json.loads((split / "config.json").read_text())
            del config["actor_logit_l2"], before["actor_logit_l2"]
            (split / "config.json").write_text(json.dumps(config), encoding="utf-8")
            save_resume(split, "DDPG", before)
            self.assertEqual(before["scene"]["start_kind"], "assisted")
            self.assertTrue(before["scene"]["pick_demo_selected"])
            self.assertFalse(before["scene"]["demo_grasped"])
            self.assertEqual(len(before["replay"]["demo_slots"]), 1)
            handoff_step = baseline["progress"]["pick_demo_steps"]
            self.assertGreater(handoff_step, 1)
            main(["--resume", str(split), "--steps", str(handoff_step)])
            after = load_resume(split, "DDPG")
            self.assertTrue(ready_for_handoff(after["scene"]["obs"], require_open=True))
            self.assertEqual(after["actor_logit_l2"], 0.)
            self.assertEqual(after["her_strategy"], OPEN_APPROACH_STRATEGY)
            self.assertFalse(after["scene"]["approach_active"] or after["scene"]["demo_grasped"])
            self.assertFalse(after["scene"]["hold_closed_selected"])
            self.assertEqual(after["progress"]["approach_handoffs"], 1)
            main(["--resume", str(split), "--steps", "17"])
            restored = load_resume(split, "DDPG")
            progress = restored["progress"]
            self.assertEqual((progress["pick_demo_attempts"], progress["approach_handoffs"]), (1, 1))
            self.assertEqual(progress["pick_demo_steps"], handoff_step)
            self.assertLess(progress["pick_demo_steps"], 17)
            self.assertGreater(progress["total_demo_draws"], 0)
            self.assertGreater(progress["updates"], 0)
            self.assertEqual({k: v for k, v in progress.items() if k != "elapsed_s"},
                             {k: v for k, v in baseline["progress"].items() if k != "elapsed_s"})
            for name in ("active", "demo_slots", "real_fifo", "priorities"):
                np.testing.assert_array_equal(restored["replay"][name], baseline["replay"][name])
            for expected, actual in zip(baseline["replay"]["columns"], restored["replay"]["columns"]):
                np.testing.assert_array_equal(expected, actual)
            for model in ("actor", "critic", "target_actor", "target_critic"):
                torch.testing.assert_close(restored["agent"][model], baseline["agent"][model], rtol=0, atol=0)

    def test_old_independent_demo_checkpoint_keeps_original_reset_and_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            # The older run stored the selected collector only in start_kind.
            with patch("ddpg_goal_relabel.train.DEFAULT_STRATEGY", RLFD_STRATEGY):
                old = collect(directory, 4, 12, 1, "--aligned-start-probability", "1", "--pick-demo-max-grasps", "2")
            self.assertEqual(old["scene"]["start_kind"], "demo")
            self.assertFalse(old["scene"]["demo_grasped"])
            old["her_strategy"] = RLFD_STRATEGY
            old["scene"].pop("pick_demo_selected", None)
            old["progress"].pop("aligned_policy", None)
            save_resume(directory, "DDPG", old)
            config = json.loads((directory / "config.json").read_text())
            config["her_strategy"] = RLFD_STRATEGY
            (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
            main(["--resume", str(directory), "--steps", "13"])
            result = load_resume(directory, "DDPG")
            row, = json_rows(directory / "progress.jsonl")
        self.assertEqual(result["her_strategy"], "rlfd_pick_future_place")
        self.assertEqual(row["start_kind"], "demo")
        self.assertFalse(row["aligned_start_requested"])
        self.assertTrue(row["episode_demo_grasped"])
        self.assertEqual(result["progress"]["pick_demo_attempts"], 2)
        self.assertEqual(result["progress"]["pick_demo_successes"], 1)
        self.assertEqual(result["scene"]["start_kind"], "demo")

    def test_policy_takes_over_before_grasp_and_only_real_future_carry_enters_her(self):
        policy_states = []
        policy_commands = []
        horizon = 24

        def lift(agent, state, noise):
            policy_states.append(state.copy())
            low, high = action_bounds(torch.from_numpy(state))
            # Try to close even during guidance, then carry and release.
            release = state[26] >= (horizon - 1) / horizon - 1e-6
            gripper = high[3] if release else low[3]
            dz = min(.30, float(high[2])) if state[22] else 0.
            command = np.array([0., 0., dz, float(gripper)], dtype=np.float32)
            policy_commands.append(command.copy())
            return command

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with patch.object(DDPG, "act", lift), patch("ddpg_goal_relabel.hindsight.generate") as pick_her:
                snapshot = collect(directory, horizon + 1, horizon, 1, "--aligned-start-probability", "1",
                                   "--aligned-hold-closed-probability", "0", "--max-her-fraction", ".8")
            pick_her.assert_not_called()
            goal_tolerance = json.loads((directory / "config.json").read_text(encoding="utf-8"))["goal_tolerance"]
            report, = json_rows(directory / "her_episodes.jsonl")
            row, = json_rows(directory / "progress.jsonl")
            weights = RewardWeights(**json.loads((directory / "config.json").read_text(encoding="utf-8"))["weights"])
        self.assertEqual(report["source_start_kind"], "assisted")
        self.assertTrue(report["source_pick_demo_selected"])
        self.assertFalse(report["source_hold_closed_selected"])
        self.assertTrue(row["aligned_start_requested"] and row["pick_demo_selected"])
        self.assertFalse(row["episode_demo_grasped"])
        self.assertTrue(row["events"]["grasped"])
        self.assertEqual(row["forced_hold_steps"], 0)
        self.assertEqual(row["aligned_totals"]["episodes"], 1)
        self.assertEqual(row["demo_totals"]["episodes"], 1)
        self.assertEqual(row["demo_totals"]["grasped"], 0)
        self.assertEqual(row["aligned_policy_totals"]["grasped"], 1)
        self.assertEqual(row["aligned_policy_totals"]["episodes"], 1)
        self.assertEqual(row["natural_totals"]["episodes"], 0)
        self.assertEqual(report["her_pick_prefix_transitions"], 0)
        path, = report["trajectories"]
        self.assertEqual((path["kind"], path["admission"]), ("real_carry_future_goal", "admitted"))
        grasp_step = path["source_grasp_step"]
        self.assertLess(grasp_step, path["goal_source_step"])
        self.assertLessEqual(path["goal_source_step"], horizon)
        handoff_step = row["handoff_step"]
        self.assertEqual(row["episode_demo_steps"], handoff_step)
        self.assertEqual(grasp_step, handoff_step + 1)
        self.assertGreaterEqual(path["first_hit_displacement_m"], GOAL_RADIUS)
        self.assertEqual(snapshot["progress"]["pick_demo_attempts"], 1)
        self.assertEqual(snapshot["scene"]["start_kind"], "natural")
        self.assertFalse(snapshot["scene"]["pick_demo_selected"])  # Success budget was exhausted.
        self.assertEqual(len(policy_states), horizon + 1)

        replay = snapshot["replay"]
        index = {slot: i for i, slot in enumerate(replay["active"])}
        real = [index[slot] for slot in replay["real_fifo"]]
        np.testing.assert_array_equal(replay["demo_slots"], replay["real_fifo"][:handoff_step])
        states, actions, rewards, next_states, terminals = replay["columns"]
        np.testing.assert_array_equal(policy_states, states[real])
        first_open = handoff_step - row["demo_open_steps"]
        self.assertGreater(first_open, 0)
        self.assertLess(first_open, handoff_step)
        np.testing.assert_array_equal(np.array(policy_commands)[:first_open, 3], actions[real[:first_open], 3])
        self.assertGreater(actions[real[first_open], 3], 0.)
        self.assertTrue(np.all(actions[real[first_open:handoff_step], 3] >= 0))
        np.testing.assert_array_equal(policy_commands[handoff_step:], actions[real[handoff_step:]])
        self.assertLess(actions[real[handoff_step], 3], 0.)
        self.assertGreater(actions[real[horizon - 1], 3], 0.)
        her_slots, = replay["her_fifo"]
        her = [index[slot] for slot in her_slots]
        self.assertEqual(len(her), path["transitions"])

        # Replay the executed commands in a second simulator and verify both data sources.
        goal = np.asarray(path["goal_xyz"], dtype=np.float32)
        self.assertGreater(np.linalg.norm(goal - path["initial_box_xyz"]), GOAL_RADIUS)
        with closing(make_env(episode_horizon=horizon, goal_tolerance=goal_tolerance, weights=weights)) as env:
            obs = Scene(env, row["reset_seed"], 1).obs
            for step, i in enumerate(real[:horizon], 1):
                env.record_carry_substeps = bool(obs["holding"][0])
                state = encode(obs, head_geometry="both")
                np.testing.assert_array_equal(states[i], state)
                if step <= handoff_step:
                    robot = obs["observation"]
                    if step <= first_open + 1:
                        distance = np.linalg.norm(robot[:3] - obs["achieved_goal"])
                        self.assertEqual(distance <= DEFAULT_RLFD_OPEN_RADIUS, step == first_open + 1)
                    expected = scripted_approach_action(obs, policy_commands[step - 1])
                    if step > first_open:
                        _, upper = bounds_numpy(robot[:3], robot[6])
                        expected[3] = max(0., upper[3])
                    np.testing.assert_array_equal(actions[i], expected)
                if step == grasp_step:
                    self.assertTrue(ready_for_handoff(obs, require_open=True))
                after, reward, terminated, truncated, info = env.step(actions[i])
                np.testing.assert_array_equal(next_states[i], encode(after, head_geometry="both"))
                self.assertEqual(rewards[i], np.float32(reward))
                self.assertEqual(terminals[i], terminated)
                self.assertEqual(info["grasp_event"], step == grasp_step)
                if step == path["goal_source_step"]:
                    source, = [frame for elapsed, frame, eligible in info["carry_substeps"]
                               if eligible and elapsed == path["goal_source_elapsed_s"]]
                    np.testing.assert_array_equal(goal, source["achieved_goal"])
                if grasp_step < step <= grasp_step + len(her):
                    self.assertTrue(info["carry_continuous"])
                    j = her[step - grasp_step - 1]
                    hit = next(((elapsed, frame) for elapsed, frame, eligible in info["carry_substeps"]
                                if eligible and np.linalg.norm(frame["achieved_goal"] - goal) < goal_tolerance), None)
                    elapsed, end = hit if hit else (info["step_duration"], after)
                    for stored, frame in ((states[j], obs), (next_states[j], end)):
                        np.testing.assert_array_equal(stored, encode({**frame, "desired_goal": goal}, head_geometry="both"))
                    np.testing.assert_array_equal(actions[j], actions[i])
                    expected_reward = reward_for_step(actions[i], elapsed, placed=bool(hit), weights=weights)
                    self.assertEqual(rewards[j], np.float32(expected_reward))
                    self.assertEqual(bool(hit), j == her[-1])
                    self.assertEqual(terminals[j], bool(hit))
                obs = after


if __name__ == "__main__":
    unittest.main()
